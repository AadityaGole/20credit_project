"""Dataset-independent Thought -> Action -> Result monotonic refinement engine."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, Sequence

from agents.negation_prober import (
    NegationProbeResult,
    extract_test_functions,
    format_negation_probes_for_prompt,
    normalize_test_name,
)
from agents.refinement_memory import (
    AdaptiveTemperatureSchedule,
    RefinementMemory,
    SemanticPatternMemory,
)


@dataclass
class FailureDetail:
    test_name: str
    suite: str  # "unit_tests" | "property_tests" | "structural" | "runtime"
    message: str
    details: str = ""
    test_source: str = ""
    failing_inputs: dict[str, Any] = field(default_factory=dict)
    spec_context: str = ""
    extra_context: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationSnapshot:
    passed_tests: list[str] = field(default_factory=list)
    failed_tests: list[str] = field(default_factory=list)
    failures: list[FailureDetail] = field(default_factory=list)
    extra_penalty: int = 0
    raw_report: Any = None

    @property
    def score(self) -> tuple[int, int, int]:
        """Lexicographic quality score: maximize passing tests, minimize failures & penalties."""
        return (len(self.passed_tests), -len(self.failed_tests), -self.extra_penalty)

    @property
    def is_clean(self) -> bool:
        return len(self.failed_tests) == 0 and len(self.failures) == 0 and self.extra_penalty == 0

    def regressed_from(self, baseline_passed: Sequence[str]) -> list[str]:
        current = set(self.passed_tests)
        return sorted(t for t in set(baseline_passed) if t not in current)


@dataclass
class ProposedAction:
    thought: str
    action_summary: str
    payload: Any
    no_op_reason: str = ""
    raw_response: str = ""


class RefinementAdapter(Protocol):
    """Dataset-specific thin bridge plugged into the dataset-independent refinement engine."""

    def evaluate(self, candidate: Any) -> EvaluationSnapshot: ...

    def probe_negations(
        self, candidate: Any, snapshot: EvaluationSnapshot
    ) -> list[NegationProbeResult]: ...

    def propose_actions(
        self,
        *,
        candidate: Any,
        snapshot: EvaluationSnapshot,
        memory: RefinementMemory,
        negation_probes: list[NegationProbeResult],
        semantic_lessons: list[str],
        temperature: float,
        num_candidates: int,
    ) -> list[ProposedAction]: ...

    def apply_action(self, candidate: Any, action: ProposedAction) -> Any: ...


@dataclass
class RefinementResult:
    initial_candidate: Any
    final_candidate: Any
    initial_snapshot: EvaluationSnapshot
    final_snapshot: EvaluationSnapshot
    improved: bool
    rounds_executed: int
    memory: RefinementMemory
    negation_probes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "improved": self.improved,
            "rounds_executed": self.rounds_executed,
            "initial_score": list(self.initial_snapshot.score),
            "final_score": list(self.final_snapshot.score),
            "initial_passed_tests": self.initial_snapshot.passed_tests,
            "initial_failed_tests": self.initial_snapshot.failed_tests,
            "final_passed_tests": self.final_snapshot.passed_tests,
            "final_failed_tests": self.final_snapshot.failed_tests,
            "negation_probes": self.negation_probes,
            "memory": self.memory.to_dict(),
        }


def match_formal_spec_context(
    test_name: str,
    test_source: str,
    formal_spec: dict[str, Any] | None,
) -> str:
    """Match a failing test to relevant formal specification operations without dataset assumptions."""
    if not isinstance(formal_spec, dict):
        return ""
    operations = formal_spec.get("operations", [])
    if not isinstance(operations, list) or not operations:
        return ""
    blob = f"{test_name}\n{test_source}".lower()
    matched: list[str] = []
    for op in operations:
        if not isinstance(op, dict):
            continue
        op_name = str(op.get("operationName") or op.get("operationId") or "")
        if len(operations) == 1 or (op_name and op_name.lower() in blob):
            pre = op.get("Precondition", "")
            post = op.get("Postcondition", "")
            invs = op.get("invariants", [])
            acts = op.get("actionable_sentences", [])
            parts = [f"Operation `{op_name or 'OP'}`:"]
            if pre:
                parts.append(f"  Precondition: {pre}")
            if post:
                parts.append(f"  Postcondition: {post}")
            if invs:
                parts.append(f"  Invariants: {invs}")
            if acts:
                parts.append(f"  Requirements: {acts[:3]}")
            matched.append("\n".join(parts))
    return "\n".join(matched[:3])


def format_protected_passing_tests(
    passed_tests: Sequence[str],
    *,
    test_sources: Sequence[str] = (),
) -> str:
    """Render already-passing tests as explicit non-regression constraints."""
    if not passed_tests:
        return "No tests currently passing yet."
    func_map: dict[str, str] = {}
    for src in test_sources:
        if src:
            func_map.update(extract_test_functions(src))

    lines = [
        f"Total currently passing tests: {len(passed_tests)}.",
        "STRICT NON-REGRESSION RULE: Your edit MUST preserve ALL of the following passing checks:",
    ]
    for raw_name in passed_tests:
        norm = normalize_test_name(raw_name)
        src = func_map.get(norm, "")
        assert_preview = ""
        if src:
            asserts = [
                ln.strip() for ln in src.splitlines() if ln.strip().startswith("assert ")
            ]
            if asserts:
                assert_preview = f" | Protects: {'; '.join(asserts[:2])}"
        lines.append(f"  ✓ `{raw_name}`{assert_preview}")
    return "\n".join(lines)


def format_enriched_failures(
    failures: Sequence[FailureDetail],
    *,
    negation_probes: Sequence[NegationProbeResult] = (),
) -> str:
    """Format detailed failing property/unit test evidence including negation probes."""
    if not failures:
        return "No failing tests."
    probe_by_test = {p.test_name: p for p in negation_probes}
    blocks: list[str] = []
    for idx, f in enumerate(failures, 1):
        norm = normalize_test_name(f.test_name)
        probe = probe_by_test.get(norm)
        lines = [
            "======================================================================",
            f"FAILING TEST #{idx} [{f.suite}]: `{f.test_name}`",
            "======================================================================",
            f"• Failure Message:\n  {f.message.strip() or 'Assertion failed'}",
        ]
        if f.details:
            relevant = [
                ln for ln in f.details.splitlines()
                if ln.strip().startswith(">") or ln.strip().startswith("E   ") or "assert" in ln or "Falsifying example" in ln
            ]
            snippet = "\n".join(relevant[:18]) if relevant else f.details[:600]
            lines.append(f"• Traceback / Counterexample:\n{snippet}")
        if f.failing_inputs:
            lines.append(
                f"• Failing Input Parameters:\n  {json.dumps(f.failing_inputs, ensure_ascii=False, default=str)}"
            )
        if f.test_source:
            lines.append(f"• Failing Test Source:\n```python\n{f.test_source.strip()}\n```")
        if f.spec_context:
            lines.append(f"• Linked Formal Specification Contract:\n{f.spec_context}")
        if probe is not None:
            lines.append(f"• Parameter-Negation Probe:\n{format_negation_probes_for_prompt([probe])}")
        if f.extra_context:
            lines.append(f"• Runtime / Structural Diagnostics:\n  {f.extra_context}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_semantic_lessons(lessons: Sequence[str]) -> str:
    if not lessons:
        return "No matching cross-task lessons retrieved."
    return "\n".join(f"  - {lesson}" for lesson in lessons)


class MonotonicRefinementEngine:
    """Runs bounded Thought -> Action -> Result rounds with strict rollback on regression."""

    def __init__(
        self,
        *,
        max_rounds: int = 3,
        temperature_schedule: AdaptiveTemperatureSchedule | None = None,
        semantic_memory: SemanticPatternMemory | None = None,
        enable_negation_probing: bool = True,
    ) -> None:
        self.max_rounds = max(0, max_rounds)
        self.temperature_schedule = temperature_schedule or AdaptiveTemperatureSchedule()
        self.semantic_memory = semantic_memory
        self.enable_negation_probing = enable_negation_probing

    def run(self, initial_candidate: Any, adapter: RefinementAdapter) -> RefinementResult:
        initial_snapshot = adapter.evaluate(initial_candidate)
        memory = RefinementMemory(
            initial_candidate=initial_candidate,
            initial_score=initial_snapshot.score,
            initial_passed_tests=initial_snapshot.passed_tests,
            initial_extra_penalty=initial_snapshot.extra_penalty,
        )

        if initial_snapshot.is_clean or self.max_rounds == 0:
            return RefinementResult(
                initial_candidate=initial_candidate,
                final_candidate=initial_candidate,
                initial_snapshot=initial_snapshot,
                final_snapshot=initial_snapshot,
                improved=False,
                rounds_executed=0,
                memory=memory,
                negation_probes=[],
            )

        current_snapshot = initial_snapshot
        all_probes: list[dict[str, Any]] = []
        rounds_executed = 0

        for round_idx in range(1, self.max_rounds + 1):
            rounds_executed = round_idx
            negation_probes: list[NegationProbeResult] = []
            if self.enable_negation_probing:
                negation_probes = adapter.probe_negations(memory.best_candidate, current_snapshot)
                for p in negation_probes:
                    all_probes.append({"round": round_idx, **p.to_dict()})

            failure_texts = [f"{f.test_name} {f.message} {f.extra_context}" for f in current_snapshot.failures]
            semantic_lessons = (
                self.semantic_memory.lookup(failure_texts) if self.semantic_memory is not None else []
            )

            temperature, num_candidates = self.temperature_schedule.next_action_params(memory)
            actions = adapter.propose_actions(
                candidate=memory.best_candidate,
                snapshot=current_snapshot,
                memory=memory,
                negation_probes=negation_probes,
                semantic_lessons=semantic_lessons,
                temperature=temperature,
                num_candidates=num_candidates,
            )

            if not actions:
                memory.record_round(
                    round_index=round_idx,
                    temperature=temperature,
                    num_candidates=num_candidates,
                    thought="No candidate actions returned.",
                    action_summary="no_action",
                    candidate=memory.best_candidate,
                    passed_tests=current_snapshot.passed_tests,
                    failed_tests=current_snapshot.failed_tests,
                    score=current_snapshot.score,
                    accepted=False,
                    rejection_reason="empty action list",
                )
                continue

            # If every proposed action explicitly abstains (e.g. all failures are SPEC_ERRORs)
            if all(a.no_op_reason for a in actions):
                memory.record_round(
                    round_index=round_idx,
                    temperature=temperature,
                    num_candidates=len(actions),
                    thought=actions[0].thought,
                    action_summary=f"NO_OP ({actions[0].no_op_reason})",
                    candidate=memory.best_candidate,
                    passed_tests=current_snapshot.passed_tests,
                    failed_tests=current_snapshot.failed_tests,
                    score=current_snapshot.score,
                    accepted=False,
                    rejection_reason=f"abstained: {actions[0].no_op_reason}",
                )
                break

            # Evaluate all proposed candidates and pick the highest-scoring non-regressing one
            best_trial: tuple[ProposedAction, Any, EvaluationSnapshot, list[str]] | None = None
            last_trial: tuple[ProposedAction, EvaluationSnapshot] | None = None
            worst_reason = "no monotonic improvement over best checkpoint"

            for action in actions:
                if action.no_op_reason:
                    continue
                trial_candidate = adapter.apply_action(memory.best_candidate, action)
                trial_snapshot = adapter.evaluate(trial_candidate)
                last_trial = (action, trial_snapshot)
                regressed = trial_snapshot.regressed_from(memory.best_passed_tests)
                if regressed:
                    worst_reason = f"regressed on already-passing tests: {regressed}"
                    continue
                if trial_snapshot.extra_penalty > memory.best_extra_penalty:
                    worst_reason = (
                        f"introduced new structural or runtime errors "
                        f"(extra_penalty {memory.best_extra_penalty} -> {trial_snapshot.extra_penalty})"
                    )
                    continue
                if best_trial is None or trial_snapshot.score > best_trial[2].score:
                    best_trial = (action, trial_candidate, trial_snapshot, regressed)

            if best_trial is not None and best_trial[2].score > memory.best_score:
                win_action, win_candidate, win_snapshot, _ = best_trial
                memory.record_round(
                    round_index=round_idx,
                    temperature=temperature,
                    num_candidates=len(actions),
                    thought=win_action.thought,
                    action_summary=win_action.action_summary,
                    candidate=win_candidate,
                    passed_tests=win_snapshot.passed_tests,
                    failed_tests=win_snapshot.failed_tests,
                    score=win_snapshot.score,
                    accepted=True,
                    extra_penalty=win_snapshot.extra_penalty,
                )
                if self.semantic_memory is not None and win_action.thought:
                    self.semantic_memory.record_success(
                        failure_texts,
                        f"{win_action.action_summary}: {win_action.thought[:180]}",
                    )
                current_snapshot = win_snapshot
                if current_snapshot.is_clean:
                    break
            else:
                if best_trial is not None:
                    rep_action, _, rep_snap, _ = best_trial
                elif last_trial is not None:
                    rep_action, rep_snap = last_trial
                else:
                    rep_action, rep_snap = actions[0], current_snapshot
                memory.record_round(
                    round_index=round_idx,
                    temperature=temperature,
                    num_candidates=len(actions),
                    thought=rep_action.thought,
                    action_summary=rep_action.action_summary,
                    candidate=memory.best_candidate,
                    passed_tests=rep_snap.passed_tests,
                    failed_tests=rep_snap.failed_tests,
                    score=rep_snap.score,
                    accepted=False,
                    rejection_reason=worst_reason,
                    extra_penalty=rep_snap.extra_penalty,
                )

        improved = current_snapshot.score > initial_snapshot.score
        return RefinementResult(
            initial_candidate=initial_candidate,
            final_candidate=memory.best_candidate,
            initial_snapshot=initial_snapshot,
            final_snapshot=current_snapshot,
            improved=improved,
            rounds_executed=rounds_executed,
            memory=memory,
            negation_probes=all_probes,
        )
