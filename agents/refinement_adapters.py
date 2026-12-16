"""BFCL trajectory adapter for the dataset-independent MonotonicRefinementEngine."""

from __future__ import annotations

import json
import re
import sys
import uuid
from typing import Any, Callable, Sequence

from agents.bfcl_category_agent import BFCLCategoryAgent, BFCLCategoryClassification
from agents.bfcl_repair_agent import BFCLRepairAgent
from agents.negation_prober import (
    NegationProbeResult,
    extract_test_functions,
    normalize_test_name,
    probe_context_property_negations,
)
from agents.refinement_engine import (
    EvaluationSnapshot,
    FailureDetail,
    ProposedAction,
    format_protected_passing_tests,
    format_semantic_lessons,
    match_formal_spec_context,
)
from agents.refinement_memory import RefinementMemory
from structural_validator import validate_trajectory_structure
from utils.bfcl_property_tests import (
    build_property_context,
    resolve_runtime_tool_names,
    run_property_test_suite,
)

class BFCLTrajectoryRefinementAdapter:
    """Adapter for BFCL multi-turn trajectories using surgical patching + structural validation."""

    def __init__(
        self,
        *,
        prompt_entry: dict[str, Any],
        formal_spec: dict[str, Any],
        property_test_code: str,
        test_python: str,
        test_timeout_seconds: int,
        category_agent: BFCLCategoryAgent,
        repair_agent: BFCLRepairAgent,
        runtime_tool_names: Sequence[str] | None = None,
        rerollout_fn: Callable[[list[Any], int, str], list[Any]] | None = None,
    ) -> None:
        self.prompt_entry = prompt_entry
        self.formal_spec = formal_spec
        self.property_test_code = property_test_code
        self.test_python = test_python
        self.test_timeout_seconds = test_timeout_seconds
        self.category_agent = category_agent
        self.repair_agent = repair_agent
        self.rerollout_fn = rerollout_fn
        self._cached_classification: BFCLCategoryClassification | None = None
        self.last_category_classification: BFCLCategoryClassification | None = None
        self.last_repair_response: Any = None
        self._baseline_trajectory: list[Any] | None = None
        self._baseline_error_calls: set[tuple[int, str]] | None = None
        self._attempted_rerollouts: set[tuple[int, str]] = set()
        self._runtime_tool_names: set[str] = set(
            runtime_tool_names
            if runtime_tool_names is not None
            else resolve_runtime_tool_names(prompt_entry)
        )

    @staticmethod
    def _is_mock_error_response(response_text: Any) -> bool:
        """Return True when a BFCL mock tool response signals an execution error."""
        text = str(response_text or "").strip()
        if not text:
            return False
        if text.lower().startswith(("error", "invalid", "exception")):
            return True
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except Exception:
                return False
            if isinstance(parsed, dict) and parsed.get("error"):
                return True
        return False

    @classmethod
    def _diff_fs_tree(cls, base_node: Any, final_node: Any, path: str = "") -> list[str]:
        diffs: list[str] = []
        b_contents = getattr(base_node, "contents", None)
        f_contents = getattr(final_node, "contents", None)
        if isinstance(b_contents, dict) and isinstance(f_contents, dict):
            for name in sorted(set(b_contents) | set(f_contents)):
                sub_path = f"{path}/{name}" if path else name
                if name not in b_contents:
                    kind = "dir" if isinstance(getattr(f_contents[name], "contents", None), dict) else "file"
                    diffs.append(f"added_{kind}:{sub_path}")
                elif name not in f_contents:
                    kind = "dir" if isinstance(getattr(b_contents[name], "contents", None), dict) else "file"
                    diffs.append(f"removed_{kind}:{sub_path}")
                else:
                    diffs.extend(cls._diff_fs_tree(b_contents[name], f_contents[name], sub_path))
            return diffs
        b_text = getattr(base_node, "content", None)
        f_text = getattr(final_node, "content", None)
        if b_text != f_text:
            diffs.append(f"modified_file:{path or 'file'}")
        return diffs

    @classmethod
    def _diff_mock_instances(
        cls,
        base_instances: dict[str, Any],
        final_instances: dict[str, Any],
    ) -> list[str]:
        diffs: list[str] = []
        for class_name, base_inst in base_instances.items():
            final_inst = final_instances.get(class_name)
            if final_inst is None:
                continue
            try:
                base_vars = {k: v for k, v in vars(base_inst).items() if not k.startswith("_")}
                final_vars = {k: v for k, v in vars(final_inst).items() if not k.startswith("_")}
            except TypeError:
                continue
            for attr, b_val in base_vars.items():
                f_val = final_vars.get(attr)
                if hasattr(b_val, "contents") and hasattr(f_val, "contents"):
                    for d_item in cls._diff_fs_tree(b_val, f_val):
                        diffs.append(f"{class_name}.{d_item}")
                elif isinstance(b_val, dict) and isinstance(f_val, dict):
                    added_k = sorted(str(k) for k in f_val if k not in b_val)
                    removed_k = sorted(str(k) for k in b_val if k not in f_val)
                    changed_k = sorted(str(k) for k in b_val if k in f_val and b_val[k] != f_val[k])
                    if added_k:
                        diffs.append(f"{class_name}.{attr}:added={added_k[:6]}")
                    if removed_k:
                        diffs.append(f"{class_name}.{attr}:removed={removed_k[:6]}")
                    if changed_k:
                        diffs.append(f"{class_name}.{attr}:modified={changed_k[:6]}")
                elif b_val != f_val:
                    diffs.append(f"{class_name}.{attr}:{repr(b_val)[:60]}->{repr(f_val)[:60]}")
        return diffs[:16]

    @classmethod
    def run_mock_execution_with_trace(
        cls,
        prompt_entry: dict[str, Any],
        trajectory: list[Any],
    ) -> dict[str, Any]:
        """Execute trajectory against BFCL mock environments using only public config.

        Returns `{"mock_errors": [...], "execution_trace": [...], "state_diff": [...]}`.
        Zero ground truth is accessed.
        """
        empty = {"mock_errors": [], "execution_trace": [], "state_diff": []}
        involved_classes = prompt_entry.get("involved_classes")
        if not involved_classes or not isinstance(trajectory, list):
            return empty

        try:
            from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
            from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
                execute_multi_turn_func_call,
            )
            from bfcl_eval.model_handler.utils import convert_to_function_call
        except ImportError:
            return empty

        task_id = str(prompt_entry.get("id", "bfcl_task"))
        initial_config = prompt_entry.get("initial_config", {})
        long_context = "long_context" in task_id
        base_model_name = f"ref_base_{uuid.uuid4().hex[:10]}"
        eval_model_name = f"ref_eval_{uuid.uuid4().hex[:10]}"
        mock_errors: list[dict[str, Any]] = []
        execution_trace: list[dict[str, Any]] = []
        state_diff: list[str] = []

        try:
            _, base_instances = execute_multi_turn_func_call(
                func_call_list=[],
                initial_config=initial_config,
                involved_classes=involved_classes,
                model_name=base_model_name,
                test_entry_id=task_id,
                long_context=long_context,
            )
            _, final_instances = execute_multi_turn_func_call(
                func_call_list=[],
                initial_config=initial_config,
                involved_classes=involved_classes,
                model_name=eval_model_name,
                test_entry_id=task_id,
                long_context=long_context,
            )
            for turn_idx, turn in enumerate(trajectory):
                if not isinstance(turn, list):
                    continue
                for step_idx, step in enumerate(turn):
                    if isinstance(step, str):
                        continue
                    try:
                        call_strings = convert_to_function_call(step)
                    except Exception as exc:
                        err_msg = f"Failed to convert step to function call: {exc}"
                        mock_errors.append({
                            "turn_index": turn_idx,
                            "step_index": step_idx,
                            "call": repr(step)[:160],
                            "error": err_msg,
                        })
                        execution_trace.append({
                            "turn_index": turn_idx,
                            "step_index": step_idx,
                            "call": repr(step)[:100],
                            "output": err_msg[:180],
                        })
                        continue
                    if not call_strings:
                        continue
                    try:
                        results, final_instances = execute_multi_turn_func_call(
                            func_call_list=call_strings,
                            initial_config=initial_config,
                            involved_classes=involved_classes,
                            model_name=eval_model_name,
                            test_entry_id=task_id,
                            long_context=long_context,
                        )
                    except Exception as exc:
                        err_msg = f"Mock environment execution failed: {exc}"
                        mock_errors.append({
                            "turn_index": turn_idx,
                            "step_index": step_idx,
                            "call": "; ".join(call_strings)[:160],
                            "error": err_msg,
                        })
                        execution_trace.append({
                            "turn_index": turn_idx,
                            "step_index": step_idx,
                            "call": "; ".join(call_strings)[:100],
                            "output": err_msg[:180],
                        })
                        continue
                    for call_str, res_str in zip(call_strings, results):
                        execution_trace.append({
                            "turn_index": turn_idx,
                            "step_index": step_idx,
                            "call": call_str,
                            "output": str(res_str)[:180],
                        })
                        if cls._is_mock_error_response(res_str):
                            mock_errors.append({
                                "turn_index": turn_idx,
                                "step_index": step_idx,
                                "call": call_str,
                                "error": str(res_str),
                            })
            state_diff = cls._diff_mock_instances(base_instances, final_instances)
        finally:
            for prefix in (base_model_name, eval_model_name):
                for class_name in involved_classes:
                    inst_name = re.sub(
                        r"[-./]",
                        "_",
                        f"{prefix}_{task_id}_{class_name}_instance",
                    )
                    multi_turn_utils.__dict__.pop(inst_name, None)

        return {
            "mock_errors": mock_errors,
            "execution_trace": execution_trace,
            "state_diff": state_diff,
        }

    @classmethod
    def run_mock_execution(
        cls,
        prompt_entry: dict[str, Any],
        trajectory: list[Any],
    ) -> list[dict[str, Any]]:
        """Execute a trajectory against BFCL mock environments using only public prompt config.

        Returns a list of error records without consulting any ground-truth answers.
        If `bfcl_eval` is not installed in the active Python environment, returns `[]`.
        """
        return cls.run_mock_execution_with_trace(prompt_entry, trajectory)["mock_errors"]

    @classmethod
    def analyze_state_diff_issues(
        cls,
        prompt_entry: dict[str, Any],
        trajectory: list[Any],
        state_diff: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Flag unrequested creations/removals directly from public prompt + mock state diff."""
        if not state_diff or not isinstance(trajectory, list):
            return []

        question_turns = prompt_entry.get("question", [])
        turn_texts: list[str] = []
        for turn in question_turns:
            if isinstance(turn, list):
                turn_texts.append(
                    " ".join(
                        str(m.get("content", ""))
                        for m in turn
                        if isinstance(m, dict) and m.get("role") == "user"
                    ).lower()
                )
            else:
                turn_texts.append("")
        all_user_text = " ".join(turn_texts)

        creation_verb_re = re.compile(r"\b(create|make|mkdir|touch|new|save|write|backup|copy|cp|mv|move)\b")
        deletion_verb_re = re.compile(r"\b(delete|remove|rm|rmdir|discard|erase|clear)\b")

        # Index filesystem mutation calls per turn
        mutations_by_target: dict[str, list[tuple[int, str]]] = {}
        removals_by_target: dict[str, list[tuple[int, str]]] = {}
        for t_idx, turn in enumerate(trajectory):
            if not isinstance(turn, list):
                continue
            for step in turn:
                step_items = step if isinstance(step, list) else ([step] if isinstance(step, dict) else [])
                for call_obj in step_items:
                    if not isinstance(call_obj, dict):
                        continue
                    for tool_name, raw_args in call_obj.items():
                        try:
                            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except Exception:
                            args = {}
                        if not isinstance(args, dict):
                            args = {}
                        vals = [str(v) for v in args.values() if isinstance(v, str)]
                        if tool_name in {"mkdir", "touch", "echo"}:
                            for v in vals:
                                base = v.rstrip("/").rsplit("/", 1)[-1]
                                if base:
                                    mutations_by_target.setdefault(base, []).append((t_idx, tool_name))
                        elif tool_name in {"cp", "mv"} and "destination" in args:
                            dest = str(args.get("destination", "")).rstrip("/").rsplit("/", 1)[-1]
                            if dest:
                                mutations_by_target.setdefault(dest, []).append((t_idx, tool_name))
                        if tool_name in {"rm", "rmdir"}:
                            for v in vals:
                                base = v.rstrip("/").rsplit("/", 1)[-1]
                                if base:
                                    removals_by_target.setdefault(base, []).append((t_idx, tool_name))

        issues: list[dict[str, Any]] = []
        seen_msgs: set[str] = set()
        for entry in state_diff:
            if ".added_file:" in entry or ".added_dir:" in entry:
                target_path = entry.split(":", 1)[1]
                base = target_path.rstrip("/").rsplit("/", 1)[-1]
                for t_idx, tool_name in mutations_by_target.get(base, []):
                    t_text = turn_texts[t_idx] if t_idx < len(turn_texts) else all_user_text
                    if base.lower() not in all_user_text or not creation_verb_re.search(t_text):
                        msg = (
                            f"Turn {t_idx} created '{target_path}' via {tool_name}, "
                            "which was not requested as a creation/write in that turn"
                        )
                        if msg not in seen_msgs:
                            seen_msgs.add(msg)
                            issues.append({
                                "check": "unrequested_state_creation",
                                "turn_index": t_idx,
                                "target": target_path,
                                "message": msg,
                            })
            elif ".removed_file:" in entry or ".removed_dir:" in entry:
                target_path = entry.split(":", 1)[1]
                base = target_path.rstrip("/").rsplit("/", 1)[-1]
                for t_idx, tool_name in removals_by_target.get(base, []):
                    t_text = turn_texts[t_idx] if t_idx < len(turn_texts) else all_user_text
                    if not deletion_verb_re.search(t_text):
                        msg = (
                            f"Turn {t_idx} removed '{target_path}' via {tool_name} even though "
                            "the user did not request deleting it (destructive workaround)"
                        )
                        if msg not in seen_msgs:
                            seen_msgs.add(msg)
                            issues.append({
                                "check": "unrequested_state_removal",
                                "turn_index": t_idx,
                                "target": target_path,
                                "message": msg,
                            })
        return issues

    @classmethod
    def infer_fail_turn(
        cls,
        candidate: list[Any],
        expected_turns: int,
        mock_errors: Sequence[dict[str, Any]],
        state_diff: Sequence[str],
        state_issues: Sequence[dict[str, Any]],
    ) -> int:
        if len(candidate) < expected_turns:
            return max(0, len(candidate) - 1)
        if mock_errors:
            return min(int(e.get("turn_index", 0)) for e in mock_errors)
        if state_issues:
            return min(int(s.get("turn_index", 0)) for s in state_issues)
        # Match state_diff basenames against candidate tool calls to find the earliest touching turn
        diff_bases: set[str] = set()
        for entry in state_diff:
            if ":" in entry:
                rhs = entry.split(":", 1)[1]
                if "/" in rhs or "." in rhs or rhs.isidentifier():
                    diff_bases.add(rhs.rstrip("/").rsplit("/", 1)[-1].lower())
        if diff_bases:
            for t_idx, turn in enumerate(candidate):
                if not isinstance(turn, list):
                    continue
                blob = json.dumps(turn, ensure_ascii=False).lower()
                if any(b in blob for b in diff_bases):
                    return t_idx
        return 0

    def evaluate(self, candidate: list[Any]) -> EvaluationSnapshot:
        is_initial_eval = self._baseline_trajectory is None
        if is_initial_eval:
            self._baseline_trajectory = json.loads(json.dumps(candidate))

        prop_ctx = build_property_context(
            self.prompt_entry,
            {"result": candidate},
            self.formal_spec,
        )
        report = run_property_test_suite(
            self.property_test_code,
            prop_ctx,
            python_executable=self.test_python,
            timeout_seconds=self.test_timeout_seconds,
        )
        mock_info = self.run_mock_execution_with_trace(self.prompt_entry, candidate)
        mock_errors = mock_info["mock_errors"]
        execution_trace = mock_info["execution_trace"]
        state_diff = mock_info["state_diff"]
        state_issues = self.analyze_state_diff_issues(self.prompt_entry, candidate, state_diff)
        if is_initial_eval:
            self._baseline_error_calls = {
                (int(e["turn_index"]), str(e.get("call", "")).split("(", 1)[0].strip())
                for e in mock_errors
                if isinstance(e.get("turn_index"), int)
            }
        structural_findings = validate_trajectory_structure(
            str(self.prompt_entry.get("id", "bfcl_task")),
            self.prompt_entry.get("question", []),
            prop_ctx.get("TOOL_SCHEMAS", []),
            candidate,
            baseline_trajectory=self._baseline_trajectory,
            extra_allowed_tools=self._runtime_tool_names,
            baseline_error_calls=self._baseline_error_calls,
        )

        fn_map = extract_test_functions(self.property_test_code)
        passed_tests = list(report.get("passed_tests", []))
        failed_tests = list(report.get("failed_tests", []))
        failures: list[FailureDetail] = []

        structural_summary = (
            "; ".join(f"[{f['check']}] {f['message']}" for f in structural_findings)
            if structural_findings
            else ""
        )
        runtime_summary = (
            "; ".join(
                f"[turn {e['turn_index']} step {e['step_index']} {e['call']}] {e['error']}"
                for e in mock_errors
            )
            if mock_errors
            else ""
        )
        combined_extra = " | ".join(part for part in (structural_summary, runtime_summary) if part)

        for fail in report.get("failures", []):
            t_name = normalize_test_name(fail.get("test", "property_test"))
            t_src = fn_map.get(t_name, "")
            failures.append(
                FailureDetail(
                    test_name=t_name or "property_test",
                    suite="property_tests",
                    message=fail.get("message", "Assertion failed"),
                    details=fail.get("details", ""),
                    test_source=t_src,
                    spec_context=match_formal_spec_context(t_name, t_src, self.formal_spec),
                    extra_context=combined_extra,
                )
            )

        if structural_findings:
            failures.append(
                FailureDetail(
                    test_name="structural_validation",
                    suite="structural",
                    message=f"{len(structural_findings)} structural validation issue(s)",
                    details=structural_summary,
                )
            )

        if mock_errors:
            failures.append(
                FailureDetail(
                    test_name="mock_runtime_execution",
                    suite="runtime",
                    message=f"{len(mock_errors)} mock backend execution error(s)",
                    details=runtime_summary,
                    extra_context=structural_summary,
                )
            )

        if state_issues:
            state_issue_summary = "; ".join(f"[{s['check']}] {s['message']}" for s in state_issues)
            failures.append(
                FailureDetail(
                    test_name="mock_state_diff_check",
                    suite="runtime",
                    message=f"{len(state_issues)} unrequested state mutation(s)",
                    details=state_issue_summary,
                    extra_context=runtime_summary,
                )
            )

        return EvaluationSnapshot(
            passed_tests=passed_tests,
            failed_tests=failed_tests,
            failures=failures,
            extra_penalty=len(structural_findings) + len(mock_errors) + len(state_issues),
            raw_report={
                "property_report": report,
                "structural_findings": structural_findings,
                "mock_errors": mock_errors,
                "execution_trace": execution_trace,
                "state_diff": state_diff,
                "state_issues": state_issues,
            },
        )

    def probe_negations(
        self, candidate: list[Any], snapshot: EvaluationSnapshot
    ) -> list[NegationProbeResult]:
        prop_report = (snapshot.raw_report or {}).get("property_report", {})
        raw_failures = prop_report.get("failures", [])
        if not raw_failures:
            return []
        prop_ctx = build_property_context(
            self.prompt_entry,
            {"result": candidate},
            self.formal_spec,
        )
        return probe_context_property_negations(
            test_source=self.property_test_code,
            context=prop_ctx,
            failures=raw_failures,
            python_executable=self.test_python,
            timeout_seconds=self.test_timeout_seconds,
        )

    def propose_actions(
        self,
        *,
        candidate: list[Any],
        snapshot: EvaluationSnapshot,
        memory: RefinementMemory,
        negation_probes: list[NegationProbeResult],
        semantic_lessons: list[str],
        temperature: float,
        num_candidates: int,
    ) -> list[ProposedAction]:
        prop_ctx = build_property_context(
            self.prompt_entry,
            {"result": candidate},
            self.formal_spec,
        )
        raw_report = snapshot.raw_report or {}
        prop_report = raw_report.get("property_report", {})
        structural_findings = raw_report.get("structural_findings", [])
        mock_errors = raw_report.get("mock_errors", [])
        execution_trace = raw_report.get("execution_trace", [])
        state_diff = raw_report.get("state_diff", [])
        state_issues = raw_report.get("state_issues", [])

        if self._cached_classification is None:
            self._cached_classification = self.category_agent.classify(
                task_description=prop_ctx.get("TASK_DESCRIPTION", ""),
                tool_schemas=prop_ctx.get("TOOL_SCHEMAS", []),
                current_trajectory=candidate,
                property_report=prop_report,
            )
            self.last_category_classification = self._cached_classification

        passed_guard = format_protected_passing_tests(
            snapshot.passed_tests,
            test_sources=(self.property_test_code,),
        )
        extra_diag: dict[str, str] = {}
        diag_parts: list[str] = []
        if structural_findings:
            diag_parts.append("; ".join(f"[{f['check']}] {f['message']}" for f in structural_findings))
        if mock_errors:
            diag_parts.append(
                "; ".join(
                    f"[mock_runtime turn={e['turn_index']} step={e['step_index']} {e['call']}] {e['error']}"
                    for e in mock_errors
                )
            )
        if state_diff:
            diff_str = "; ".join(state_diff)
            extra_diag["mock_environment_state_diff"] = f"Initial->Final state changes: {diff_str}"
            diag_parts.append(f"[mock_state_diff] {diff_str}")
        if state_issues:
            issue_str = "; ".join(f"[{s['check']}] {s['message']}" for s in state_issues)
            extra_diag["mock_state_diff_check"] = issue_str
            diag_parts.append(issue_str)
        if execution_trace:
            trace_str = " | ".join(
                f"T{x['turn_index']}S{x['step_index']} {x['call']} -> {x['output']}"
                for x in execution_trace
            )[:1400]
            extra_diag["mock_execution_outputs"] = trace_str
        if diag_parts:
            diag_text = " | ".join(diag_parts)
            extra_diag["structural_and_runtime_diagnostics"] = diag_text
            for f in snapshot.failures:
                extra_diag[normalize_test_name(f.test_name)] = diag_text

        actions: list[ProposedAction] = []
        seen_patches: set[str] = set()
        for _ in range(max(1, num_candidates)):
            repair_res = self.repair_agent.repair(
                task_description=prop_ctx.get("TASK_DESCRIPTION", ""),
                tool_schemas=prop_ctx.get("TOOL_SCHEMAS", []),
                formal_spec=self.formal_spec,
                current_trajectory=candidate,
                property_report=prop_report,
                category_classification=self._cached_classification,
                property_test_source=self.property_test_code,
                negation_probes=negation_probes,
                passed_tests_guard=passed_guard,
                episodic_memory=memory.format_for_prompt(),
                semantic_lessons=format_semantic_lessons(semantic_lessons),
                extra_diagnostics=extra_diag,
                temperature=temperature,
            )
            self.last_repair_response = repair_res
            if not repair_res.success:
                continue
            if not repair_res.patches:
                actions.append(
                    ProposedAction(
                        thought=repair_res.thought or "Verified SPEC_ERROR / UNCLEAR; no surgical patch warranted.",
                        action_summary="no_patch",
                        payload=candidate,
                        no_op_reason="verified_spec_error_or_unclear",
                        raw_response=repair_res.raw_response,
                    )
                )
                continue
            patch_key = json.dumps(repair_res.patches, sort_keys=True, ensure_ascii=False)
            if patch_key in seen_patches:
                continue
            seen_patches.add(patch_key)
            actions.append(
                ProposedAction(
                    thought=repair_res.thought or json.dumps(repair_res.analysis, ensure_ascii=False)[:240],
                    action_summary=f"{len(repair_res.patches)} surgical patch(es): {patch_key[:180]}",
                    payload=repair_res.repaired_result,
                    raw_response=repair_res.raw_response,
                )
            )

        # Closed-loop turn re-rollout fallback only when truncated, unrequested mutations occurred, or failed prop tests + mock errors stall
        expected_turns = len(self.prompt_entry.get("question", []))
        is_truncated = len(candidate) < expected_turns
        only_no_ops = (not actions) or all(a.no_op_reason for a in actions)
        should_reroll = (
            is_truncated
            or bool(state_issues)
            or (bool(snapshot.failed_tests) and bool(mock_errors) and (only_no_ops or memory.consecutive_non_improving_rounds >= 1))
        )
        if self.rerollout_fn is not None and should_reroll:
            fail_turn = self.infer_fail_turn(candidate, expected_turns, mock_errors, state_diff, state_issues)
            reroll_key = (fail_turn, json.dumps(candidate, sort_keys=True, ensure_ascii=False))
            if reroll_key not in self._attempted_rerollouts:
                self._attempted_rerollouts.add(reroll_key)
                feedback_notes = []
                if is_truncated:
                    feedback_notes.append(
                        f"Previous attempt truncated at {len(candidate)}/{expected_turns} turns due to repeated tool errors."
                    )
                if mock_errors:
                    feedback_notes.append(
                        "Runtime errors: " + "; ".join(f"T{e['turn_index']} {e['call']} -> {e['error']}" for e in mock_errors[:3])
                    )
                if state_issues:
                    feedback_notes.append(
                        "Unrequested mutations: " + "; ".join(s["message"] for s in state_issues[:3])
                    )
                try:
                    rerolled = self.rerollout_fn(candidate, fail_turn, " | ".join(feedback_notes))
                except Exception as exc:
                    print(f"[rerollout warning] closed-loop re-rollout failed at turn {fail_turn}: {exc}", file=sys.stderr, flush=True)
                    rerolled = None
                if isinstance(rerolled, list) and rerolled != candidate:
                    actions.append(
                        ProposedAction(
                            thought=f"Closed-loop turn re-rollout from Turn {fail_turn} using simulator feedback.",
                            action_summary=f"closed_loop_rerollout(from_turn={fail_turn}, turns={len(rerolled)})",
                            payload=rerolled,
                        )
                    )
        return actions

    def apply_action(self, candidate: list[Any], action: ProposedAction) -> list[Any]:
        return action.payload

