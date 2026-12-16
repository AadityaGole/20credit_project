"""Dataset-independent parameter-value negation prober for failing property tests.

When a property test fails on a particular input or context parameter, this module
keeps the property assertion fixed and negates/inverts the parameter values of the
failing test input. Executing the same property on those negated values reveals
whether the failure is input-sensitive (discriminating) or unconditional/over-strict,
giving the refinement agent concrete causal evidence without consulting ground truth.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class NegatedProbeCase:
    param: str
    strategy: str
    original_value: Any
    negated_value: Any
    outcome: str  # "PASSED" | "FAILED" | "ERROR"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NegationProbeResult:
    test_name: str
    original_inputs: dict[str, Any] = field(default_factory=dict)
    probes: list[NegatedProbeCase] = field(default_factory=list)
    sensitivity: str = "inconclusive"  # "input_sensitive" | "invariant_failure" | "inconclusive"
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_name": self.test_name,
            "original_inputs": self.original_inputs,
            "probes": [p.to_dict() for p in self.probes],
            "sensitivity": self.sensitivity,
            "summary": self.summary,
        }


def normalize_test_name(raw_name: str) -> str:
    """Strip pytest classname prefixes and parameterization suffixes."""
    name = (raw_name or "").strip()
    if "::" in name:
        name = name.split("::")[-1]
    if "[" in name:
        name = name.split("[", 1)[0]
    return name.strip()


def extract_test_functions(source: str) -> dict[str, str]:
    """Extract top-level test_* function sources (including decorators) via AST."""
    if not source or not source.strip():
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines()
    functions: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            start_line = min(
                [node.lineno] + [dec.lineno for dec in getattr(node, "decorator_list", [])]
            )
            end_line = getattr(node, "end_lineno", None) or node.lineno
            segment = "\n".join(lines[start_line - 1 : end_line]).strip()
            if segment:
                functions[node.name] = segment
    return functions


def negate_value(value: Any, *, max_variants: int = 2) -> list[tuple[str, Any]]:
    """Deterministically generate negated/inverted test values for any Python literal."""
    variants: list[tuple[str, Any]] = []
    if isinstance(value, bool):
        variants.append(("boolean_negation", not value))
    elif isinstance(value, int):
        if value != 0:
            variants.append(("sign_negation", -value))
            variants.append(("zero_boundary", 0))
        else:
            variants.append(("negative_boundary", -1))
            variants.append(("positive_boundary", 1))
    elif isinstance(value, float):
        if value != 0.0:
            variants.append(("sign_negation", -value))
            variants.append(("zero_boundary", 0.0))
        else:
            variants.append(("negative_boundary", -1.0))
            variants.append(("positive_boundary", 1.0))
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped and re.fullmatch(r"[+-]?\d+", stripped):
            variants.append(("numeric_str_negation", str(-int(stripped))))
        if value:
            variants.append(("empty_string", ""))
            if not stripped.isdigit():
                variants.append(("case_or_prefix_negation", f"NOT_{value}" if not value.startswith("NOT_") else value[4:]))
        else:
            variants.append(("non_empty_string", "negated_input"))
    elif isinstance(value, list):
        if value:
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
                variants.append(("element_sign_negation", [-x for x in value]))
            variants.append(("empty_list", []))
        else:
            variants.append(("non_empty_list", [0]))
    elif isinstance(value, tuple):
        if value:
            variants.append(("empty_tuple", ()))
        else:
            variants.append(("non_empty_tuple", (0,)))
    elif isinstance(value, dict):
        if value:
            variants.append(("empty_dict", {}))
        else:
            variants.append(("non_empty_dict", {"negated": True}))
    elif value is None:
        variants.append(("non_none_zero", 0))
        variants.append(("non_none_str", ""))

    deduped: list[tuple[str, Any]] = []
    seen_reprs: set[str] = {repr(value)}
    for strategy, candidate in variants:
        key = repr(candidate)
        if key not in seen_reprs:
            seen_reprs.add(key)
            deduped.append((strategy, candidate))
        if len(deduped) >= max_variants:
            break
    return deduped


def _strip_hypothesis_decorators(func_source: str) -> tuple[str, list[str]]:
    """Remove @given/@settings decorators from a test function and return (source, arg_names)."""
    tree = ast.parse(func_source)
    fn = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if fn is None:
        return func_source, []
    arg_names = [a.arg for a in fn.args.args]
    lines = func_source.splitlines()
    # Slice starting at the def line to strip all decorators cleanly.
    def_offset = fn.lineno - 1
    body_src = "\n".join(lines[def_offset:]).strip()
    return body_src, arg_names


def _safe_eval_expr(node: ast.AST) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, None


def extract_failing_inputs_from_details(
    test_name: str,
    test_source: str,
    details: str,
    *,
    entry_point: str | None = None,
) -> dict[str, Any]:
    """Extract parameter bindings from Hypothesis falsifying examples or test AST literals."""
    _, param_names = _strip_hypothesis_decorators(test_source) if test_source else ("", [])

    # 1. Hypothesis Falsifying example: test_fn(x=5, y='a') or test_fn(5, 'a')
    if details:
        pattern = re.compile(
            r"Falsifying example:\s*([A-Za-z_][A-Za-z0-9_]*\([^\n]+\))"
        )
        matches = pattern.findall(details)
        if matches:
            call_expr = matches[-1].strip()
            try:
                parsed = ast.parse(call_expr, mode="eval").body
                if isinstance(parsed, ast.Call):
                    extracted: dict[str, Any] = {}
                    for idx, pos_arg in enumerate(parsed.args):
                        ok, val = _safe_eval_expr(pos_arg)
                        if ok:
                            p_key = param_names[idx] if idx < len(param_names) else f"arg_{idx}"
                            extracted[p_key] = val
                    for kw in parsed.keywords:
                        if kw.arg:
                            ok, val = _safe_eval_expr(kw.value)
                            if ok:
                                extracted[kw.arg] = val
                    if extracted:
                        return extracted
            except Exception:
                pass

    # 2. If the test has parameters (e.g. Hypothesis @given) but falsifying text wasn't parsed,
    # look for `where ...` / `arg = value` in traceback or provide neutral seed values.
    if param_names and details:
        extracted = {}
        for p_name in param_names:
            m = re.search(rf"\b{re.escape(p_name)}\s*=\s*([^\n,;]+)", details)
            if m:
                raw_val = m.group(1).strip()
                try:
                    extracted[p_name] = ast.literal_eval(raw_val)
                except Exception:
                    pass
        if extracted:
            return extracted

    # 3. Concrete literal call to entry_point inside unit/property test source
    if test_source and entry_point:
        try:
            tree = ast.parse(test_source)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == entry_point
                ):
                    extracted = {}
                    for idx, pos_arg in enumerate(node.args):
                        ok, val = _safe_eval_expr(pos_arg)
                        if ok:
                            extracted[f"arg_{idx}"] = val
                    for kw in node.keywords:
                        if kw.arg:
                            ok, val = _safe_eval_expr(kw.value)
                            if ok:
                                extracted[kw.arg] = val
                    if extracted:
                        return extracted
        except Exception:
            pass

    return {}


def _run_batched_probe_pytest(
    *,
    working_dir: Path,
    probe_path: Path,
    junit_path: Path,
    python_executable: str,
    timeout_seconds: int,
    python_paths: Sequence[Path] = (),
) -> dict[str, tuple[str, str]]:
    """Run batched probe tests and return {test_name: (outcome, message)}."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pythonpath = env.get("PYTHONPATH", "")
    paths = [str(p.resolve()) for p in python_paths]
    if existing_pythonpath:
        paths.append(existing_pythonpath)
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths)

    try:
        subprocess.run(
            [
                python_executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                "addopts=",
                "--junitxml",
                str(junit_path),
                str(probe_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            cwd=working_dir,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}

    outcomes: dict[str, tuple[str, str]] = {}
    if not junit_path.is_file():
        return outcomes
    try:
        root = ET.parse(junit_path).getroot()
    except ET.ParseError:
        return outcomes

    for case in root.iter("testcase"):
        name = case.get("name", "")
        failure = case.find("failure")
        error = case.find("error")
        if failure is not None:
            msg = (failure.get("message") or failure.text or "Assertion failed").strip()
            outcomes[name] = ("FAILED", msg[:240])
        elif error is not None:
            msg = (error.get("message") or error.text or "Execution error").strip()
            outcomes[name] = ("ERROR", msg[:240])
        elif case.find("skipped") is None:
            outcomes[name] = ("PASSED", "")
    return outcomes


def _summarize_probe_result(
    test_name: str,
    original_inputs: dict[str, Any],
    probes: list[NegatedProbeCase],
    original_message: str,
) -> NegationProbeResult:
    if not probes:
        return NegationProbeResult(
            test_name=test_name,
            original_inputs=original_inputs,
            probes=[],
            sensitivity="inconclusive",
            summary="No concrete input parameters could be extracted for negation probing.",
        )
    passed_count = sum(1 for p in probes if p.outcome == "PASSED")
    different_failure = any(
        p.outcome in {"FAILED", "ERROR"} and p.message and p.message != original_message
        for p in probes
    )
    if passed_count > 0 or different_failure:
        sensitivity = "input_sensitive"
        summary = (
            f"Property `{test_name}` is input-sensitive: {passed_count}/{len(probes)} "
            f"negated-input probes passed (different outcome from original failing input)."
        )
    else:
        sensitivity = "invariant_failure"
        summary = (
            f"Property `{test_name}` failed across all {len(probes)} negated-input probes "
            f"with the same signature (unconditional bug or over-strict assertion)."
        )
    return NegationProbeResult(
        test_name=test_name,
        original_inputs=original_inputs,
        probes=probes,
        sensitivity=sensitivity,
        summary=summary,
    )


def _rewrite_literal_call_for_probe(
    test_source: str,
    *,
    entry_point: str,
    target_param: str,
    negated_value: Any,
    probe_fn_name: str,
) -> str | None:
    """Rewrite a zero-arg test function by negating one literal arg passed to entry_point."""
    try:
        tree = ast.parse(test_source)
    except SyntaxError:
        return None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return None

    replaced = False

    class _CallRewriter(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            nonlocal replaced
            self.generic_visit(node)
            if not replaced and isinstance(node.func, ast.Name) and node.func.id == entry_point:
                if target_param.startswith("arg_"):
                    try:
                        idx = int(target_param.split("_", 1)[1])
                    except ValueError:
                        return node
                    if 0 <= idx < len(node.args):
                        node.args[idx] = ast.Constant(value=negated_value) if isinstance(negated_value, (int, float, str, bool, type(None))) else ast.parse(repr(negated_value), mode="eval").body
                        replaced = True
                else:
                    for kw in node.keywords:
                        if kw.arg == target_param:
                            kw.value = ast.parse(repr(negated_value), mode="eval").body
                            replaced = True
                            break
            return node

    new_fn = _CallRewriter().visit(copy.deepcopy(fn))
    if not replaced:
        return None
    new_fn.name = probe_fn_name
    new_fn.decorator_list = []
    ast.fix_missing_locations(new_fn)
    return ast.unparse(new_fn) if hasattr(ast, "unparse") else None


def probe_python_property_negations(
    *,
    implementation: str,
    test_source: str,
    failures: list[dict[str, Any]],
    entry_point: str | None = None,
    python_executable: str | None = None,
    python_paths: Sequence[Path] = (),
    timeout_seconds: int = 8,
    max_probes_per_test: int = 4,
) -> list[NegationProbeResult]:
    """Negate failing parameter inputs for Python / Hypothesis / API-Bank property tests."""
    if not test_source.strip() or not failures:
        return []

    func_map = extract_test_functions(test_source)
    if not func_map:
        return []

    # Strip top-level test functions from preamble so imports/helpers remain available
    lines = test_source.splitlines()
    try:
        tree = ast.parse(test_source)
        test_line_ranges = {
            ln
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
            for ln in range(
                min([node.lineno] + [d.lineno for d in node.decorator_list]),
                (node.end_lineno or node.lineno) + 1,
            )
        }
        test_preamble = "\n".join(
            line for idx, line in enumerate(lines, 1) if idx not in test_line_ranges
        ).strip()
    except SyntaxError:
        test_preamble = ""

    probe_defs: list[str] = []
    probe_specs: list[tuple[str, str, str, Any, Any, str]] = []
    # Keep track of original inputs & failures without extractable inputs
    test_inputs_by_name: dict[str, dict[str, Any]] = {}
    orig_msg_by_name: dict[str, str] = {}
    ordered_tests: list[str] = []

    probe_counter = 0
    for fail in failures:
        raw_name = fail.get("test", "")
        t_name = normalize_test_name(raw_name)
        if not t_name or t_name not in func_map:
            continue
        if t_name in ordered_tests:
            continue
        ordered_tests.append(t_name)
        t_src = func_map[t_name]
        details = fail.get("details", "") or ""
        orig_msg = (fail.get("message") or "").strip()
        orig_msg_by_name[t_name] = orig_msg

        orig_inputs = extract_failing_inputs_from_details(
            t_name, t_src, details, entry_point=entry_point
        )
        test_inputs_by_name[t_name] = orig_inputs

        unwrapped_src, param_names = _strip_hypothesis_decorators(t_src)
        if not orig_inputs and param_names:
            # Fallback: probe standard boundary/negated values for @given parameters
            seed = {p: 0 for p in param_names}
            orig_inputs = seed
            test_inputs_by_name[t_name] = seed

        if not orig_inputs:
            continue

        added_for_test = 0
        if param_names:
            # Parameterized property test (e.g. Hypothesis @given): call unwrapped function directly
            target_fn = f"_target_{t_name}"
            renamed_unwrapped = re.sub(
                rf"^def\s+{re.escape(t_name)}\b",
                f"def {target_fn}",
                unwrapped_src,
                count=1,
            )
            probe_defs.append(renamed_unwrapped)
            for p_name, p_val in orig_inputs.items():
                if added_for_test >= max_probes_per_test:
                    break
                for strategy, neg_val in negate_value(p_val, max_variants=2):
                    if added_for_test >= max_probes_per_test:
                        break
                    mutated_inputs = dict(orig_inputs)
                    mutated_inputs[p_name] = neg_val
                    call_args = [
                        repr(mutated_inputs[arg])
                        for arg in param_names
                        if arg in mutated_inputs
                    ]
                    if len(call_args) != len(param_names):
                        continue
                    probe_fn_name = f"test_negprobe_{probe_counter}"
                    probe_counter += 1
                    probe_defs.append(
                        f"def {probe_fn_name}():\n"
                        f"    {target_fn}({', '.join(call_args)})\n"
                    )
                    probe_specs.append((probe_fn_name, t_name, p_name, p_val, neg_val, strategy))
                    added_for_test += 1
        elif entry_point:
            # Zero-arg test calling entry_point with literal args
            for p_name, p_val in orig_inputs.items():
                if added_for_test >= max_probes_per_test:
                    break
                for strategy, neg_val in negate_value(p_val, max_variants=1):
                    if added_for_test >= max_probes_per_test:
                        break
                    probe_fn_name = f"test_negprobe_{probe_counter}"
                    rewritten = _rewrite_literal_call_for_probe(
                        t_src,
                        entry_point=entry_point,
                        target_param=p_name,
                        negated_value=neg_val,
                        probe_fn_name=probe_fn_name,
                    )
                    if rewritten:
                        probe_counter += 1
                        probe_defs.append(rewritten)
                        probe_specs.append((probe_fn_name, t_name, p_name, p_val, neg_val, strategy))
                        added_for_test += 1

    if not probe_specs:
        return [
            _summarize_probe_result(
                t_name,
                test_inputs_by_name.get(t_name, {}),
                [],
                orig_msg_by_name.get(t_name, ""),
            )
            for t_name in ordered_tests
        ]

    py_exec = python_executable or sys.executable
    outcomes: dict[str, tuple[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="negprobe-py-") as tmpdir:
        directory = Path(tmpdir)
        if entry_point and entry_point.isidentifier() and implementation.strip():
            (directory / f"{entry_point}.py").write_text(implementation, encoding="utf-8")
            import_impl = f"from {entry_point} import *\n\n"
        else:
            import_impl = implementation + "\n\n"

        probe_module = "\n\n".join(
            part for part in (import_impl.strip(), test_preamble, *probe_defs) if part
        )
        probe_path = directory / "test_negation_probes.py"
        junit_path = directory / "probes-junit.xml"
        probe_path.write_text(probe_module + "\n", encoding="utf-8")
        outcomes = _run_batched_probe_pytest(
            working_dir=directory,
            probe_path=probe_path,
            junit_path=junit_path,
            python_executable=py_exec,
            timeout_seconds=min(timeout_seconds, 10),
            python_paths=python_paths,
        )

    probes_by_test: dict[str, list[NegatedProbeCase]] = {t: [] for t in ordered_tests}
    for probe_fn_name, t_name, p_name, orig_val, neg_val, strategy in probe_specs:
        outcome, msg = outcomes.get(probe_fn_name, ("ERROR", "Probe did not run"))
        probes_by_test[t_name].append(
            NegatedProbeCase(
                param=p_name,
                strategy=strategy,
                original_value=orig_val,
                negated_value=neg_val,
                outcome=outcome,
                message=msg,
            )
        )

    return [
        _summarize_probe_result(
            t_name,
            test_inputs_by_name.get(t_name, {}),
            probes_by_test.get(t_name, []),
            orig_msg_by_name.get(t_name, ""),
        )
        for t_name in ordered_tests
    ]


def _extract_implicated_context_params(
    test_source: str,
    details: str,
    calls: list[dict[str, Any]],
) -> list[tuple[int, str, Any]]:
    """Find (call_index, param_name, param_value) implicated by a failing context-based test."""
    text_blob = f"{test_source}\n{details}"
    # Identify parameter keys accessed via subscripts or .get('key')
    key_candidates = set(
        re.findall(r"""(?:\[|\.get\()\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]""", text_blob)
    )
    # Remove structural metadata keys of CALLS items
    key_candidates -= {"turn_index", "step_index", "tool_name", "arguments", "arguments_parse_error", "name", "parameters", "required"}

    tool_candidates = {
        call.get("tool_name")
        for call in calls
        if isinstance(call, dict) and call.get("tool_name") and call.get("tool_name") in text_blob
    }

    implicated: list[tuple[int, str, Any]] = []
    for idx, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        if tool_candidates and call.get("tool_name") not in tool_candidates:
            continue
        args = call.get("arguments")
        if not isinstance(args, dict):
            continue
        for k, v in args.items():
            if not key_candidates or k in key_candidates:
                implicated.append((idx, k, v))

    # Fallback: if tool matched nothing, inspect all calls matching key_candidates
    if not implicated and key_candidates:
        for idx, call in enumerate(calls):
            args = call.get("arguments") if isinstance(call, dict) else None
            if not isinstance(args, dict):
                continue
            for k, v in args.items():
                if k in key_candidates:
                    implicated.append((idx, k, v))
    return implicated


def _apply_context_param_override(
    context: dict[str, Any],
    *,
    call_idx: int,
    param_name: str,
    new_value: Any,
) -> dict[str, Any]:
    """Return a deep-copied context with one CALLS/TRAJECTORY parameter negated."""
    cloned = copy.deepcopy(context)
    calls = cloned.get("CALLS", [])
    if not (0 <= call_idx < len(calls)):
        return cloned
    target_call = calls[call_idx]
    if isinstance(target_call.get("arguments"), dict):
        target_call["arguments"][param_name] = new_value

    # Mirror change into TRAJECTORY so tests inspecting TRAJECTORY see the same negated value
    t_idx = target_call.get("turn_index")
    s_idx = target_call.get("step_index")
    tool_name = target_call.get("tool_name")
    trajectory = cloned.get("TRAJECTORY", [])
    if isinstance(t_idx, int) and isinstance(s_idx, int) and 0 <= t_idx < len(trajectory):
        turn = trajectory[t_idx]
        if isinstance(turn, list) and 0 <= s_idx < len(turn):
            step = turn[s_idx]
            entries = step if isinstance(step, list) else ([step] if isinstance(step, dict) else [])
            for entry in entries:
                if isinstance(entry, dict) and tool_name in entry:
                    raw = entry[tool_name]
                    if isinstance(raw, str):
                        try:
                            parsed = json.loads(raw)
                            if isinstance(parsed, dict):
                                parsed[param_name] = new_value
                                entry[tool_name] = json.dumps(parsed)
                        except Exception:
                            pass
                    elif isinstance(raw, dict):
                        raw[param_name] = new_value
    return cloned


def probe_context_property_negations(
    *,
    test_source: str,
    context: dict[str, Any],
    failures: list[dict[str, Any]],
    context_module_name: str = "bfcl_property_context",
    python_executable: str | None = None,
    timeout_seconds: int = 8,
    max_probes_per_test: int = 4,
) -> list[NegationProbeResult]:
    """Negate failing parameter values in a structured JSON context (e.g., BFCL) and re-run."""
    if not test_source.strip() or not failures:
        return []

    func_map = extract_test_functions(test_source)
    if not func_map:
        return []

    calls = context.get("CALLS", [])
    if not isinstance(calls, list):
        calls = []

    probe_specs: list[tuple[str, str, str, Any, Any, str, dict[str, Any]]] = []
    test_inputs_by_name: dict[str, dict[str, Any]] = {}
    orig_msg_by_name: dict[str, str] = {}
    ordered_tests: list[str] = []

    probe_counter = 0
    for fail in failures:
        t_name = normalize_test_name(fail.get("test", ""))
        if not t_name or t_name not in func_map or t_name in ordered_tests:
            continue
        ordered_tests.append(t_name)
        t_src = func_map[t_name]
        details = fail.get("details", "") or ""
        orig_msg = (fail.get("message") or "").strip()
        orig_msg_by_name[t_name] = orig_msg

        implicated = _extract_implicated_context_params(t_src, details, calls)
        orig_inputs = {
            f"{calls[c_idx].get('tool_name', 'call')}[#{c_idx}].{param}": val
            for c_idx, param, val in implicated[:4]
        }
        test_inputs_by_name[t_name] = orig_inputs

        added = 0
        for c_idx, param, val in implicated:
            if added >= max_probes_per_test:
                break
            for strategy, neg_val in negate_value(val, max_variants=1):
                if added >= max_probes_per_test:
                    break
                mutated_ctx = _apply_context_param_override(
                    context, call_idx=c_idx, param_name=param, new_value=neg_val
                )
                probe_fn_name = f"test_ctx_negprobe_{probe_counter}"
                probe_counter += 1
                label = f"{calls[c_idx].get('tool_name', 'call')}[#{c_idx}].{param}"
                probe_specs.append(
                    (probe_fn_name, t_name, label, val, neg_val, strategy, mutated_ctx)
                )
                added += 1

    if not probe_specs:
        return [
            _summarize_probe_result(
                t_name,
                test_inputs_by_name.get(t_name, {}),
                [],
                orig_msg_by_name.get(t_name, ""),
            )
            for t_name in ordered_tests
        ]

    py_exec = python_executable or sys.executable
    with tempfile.TemporaryDirectory(prefix="negprobe-ctx-") as tmpdir:
        working_dir = Path(tmpdir)
        # Base context module
        ctx_lines = ["import json", ""]
        for k, v in context.items():
            ctx_lines.append(f"{k} = json.loads({json.dumps(v, ensure_ascii=True)!r})")
        (working_dir / f"{context_module_name}.py").write_text(
            "\n".join(ctx_lines) + "\n", encoding="utf-8"
        )
        (working_dir / "original_suite.py").write_text(test_source + "\n", encoding="utf-8")

        probe_lines = [
            "import json",
            f"import {context_module_name} as _ctx",
            "import original_suite as _suite",
            "",
            "def _swap_ctx(payload):",
            "    saved = {k: getattr(_ctx, k, None) for k in payload}",
            "    for k, v in payload.items():",
            "        setattr(_ctx, k, v)",
            "        setattr(_suite, k, v) if hasattr(_suite, k) else None",
            "    return saved",
            "",
        ]
        for idx, (probe_fn_name, t_name, _, _, _, _, mutated_ctx) in enumerate(probe_specs):
            payload_file = working_dir / f"ctx_{idx}.json"
            payload_file.write_text(json.dumps(mutated_ctx, ensure_ascii=True), encoding="utf-8")
            probe_lines.extend([
                f"def {probe_fn_name}():",
                f"    with open({str(payload_file)!r}, 'r', encoding='utf-8') as _f:",
                "        _payload = json.load(_f)",
                "    _saved = _swap_ctx(_payload)",
                "    try:",
                f"        _suite.{t_name}()",
                "    finally:",
                "        _swap_ctx(_saved)",
                "",
            ])
        probe_path = working_dir / "test_context_negprobes.py"
        junit_path = working_dir / "ctx-probes-junit.xml"
        probe_path.write_text("\n".join(probe_lines), encoding="utf-8")
        outcomes = _run_batched_probe_pytest(
            working_dir=working_dir,
            probe_path=probe_path,
            junit_path=junit_path,
            python_executable=py_exec,
            timeout_seconds=min(timeout_seconds, 10),
        )

    probes_by_test: dict[str, list[NegatedProbeCase]] = {t: [] for t in ordered_tests}
    for probe_fn_name, t_name, label, orig_val, neg_val, strategy, _ in probe_specs:
        outcome, msg = outcomes.get(probe_fn_name, ("ERROR", "Probe did not run"))
        probes_by_test[t_name].append(
            NegatedProbeCase(
                param=label,
                strategy=strategy,
                original_value=orig_val,
                negated_value=neg_val,
                outcome=outcome,
                message=msg,
            )
        )

    return [
        _summarize_probe_result(
            t_name,
            test_inputs_by_name.get(t_name, {}),
            probes_by_test.get(t_name, []),
            orig_msg_by_name.get(t_name, ""),
        )
        for t_name in ordered_tests
    ]


def format_negation_probes_for_prompt(probes: Sequence[NegationProbeResult]) -> str:
    """Format negation probe findings cleanly for any refinement agent prompt."""
    if not probes:
        return "No parameter-negation probes available."
    blocks: list[str] = []
    for res in probes:
        lines = [
            f"- Test `{res.test_name}` | Sensitivity: {res.sensitivity}",
            f"  Summary: {res.summary}",
        ]
        if res.original_inputs:
            lines.append(f"  Original Failing Inputs: {json.dumps(res.original_inputs, ensure_ascii=False, default=str)}")
        for p in res.probes:
            lines.append(
                f"  • Negated `{p.param}` ({p.strategy}): {p.original_value!r} -> {p.negated_value!r} "
                f"=> Outcome: {p.outcome}" + (f" ({p.message})" if p.message else "")
            )
        blocks.append("\n".join(lines))
    return "\n".join(blocks)

