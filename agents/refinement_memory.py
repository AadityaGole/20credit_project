"""Dataset-independent agentic memory and adaptive temperature scheduling for refinement."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class RoundRecord:
    round_index: int
    temperature: float
    num_candidates: int
    thought: str
    action_summary: str
    passed_tests: list[str]
    failed_tests: list[str]
    regressed_tests: list[str]
    newly_fixed_tests: list[str]
    score: tuple[int, ...]
    accepted: bool
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "score": list(self.score),
        }


class RefinementMemory:
    """Short-term episodic & working-state memory for one task's refinement loop."""

    def __init__(
        self,
        *,
        initial_candidate: Any,
        initial_score: tuple[int, ...],
        initial_passed_tests: Sequence[str],
        initial_extra_penalty: int = 0,
    ) -> None:
        self.best_candidate = initial_candidate
        self.best_score: tuple[int, ...] = initial_score
        self.best_passed_tests: list[str] = list(dict.fromkeys(initial_passed_tests))
        self.best_extra_penalty: int = initial_extra_penalty
        self.rounds: list[RoundRecord] = []
        self.rejected_actions: list[str] = []

    @property
    def consecutive_non_improving_rounds(self) -> int:
        count = 0
        for rec in reversed(self.rounds):
            if rec.accepted:
                break
            count += 1
        return count

    def record_round(
        self,
        *,
        round_index: int,
        temperature: float,
        num_candidates: int,
        thought: str,
        action_summary: str,
        candidate: Any,
        passed_tests: Sequence[str],
        failed_tests: Sequence[str],
        score: tuple[int, ...],
        accepted: bool,
        rejection_reason: str = "",
        extra_penalty: int = 0,
    ) -> RoundRecord:
        prev_passed = set(self.best_passed_tests)
        curr_passed = list(dict.fromkeys(passed_tests))
        curr_passed_set = set(curr_passed)
        regressed = sorted(prev_passed - curr_passed_set)
        newly_fixed = sorted(curr_passed_set - prev_passed)

        record = RoundRecord(
            round_index=round_index,
            temperature=temperature,
            num_candidates=num_candidates,
            thought=thought.strip(),
            action_summary=action_summary.strip(),
            passed_tests=curr_passed,
            failed_tests=list(dict.fromkeys(failed_tests)),
            regressed_tests=regressed,
            newly_fixed_tests=newly_fixed,
            score=score,
            accepted=accepted,
            rejection_reason=rejection_reason,
        )
        self.rounds.append(record)

        if accepted:
            self.best_candidate = candidate
            self.best_score = score
            self.best_passed_tests = curr_passed
            self.best_extra_penalty = extra_penalty
        elif action_summary.strip():
            reason = rejection_reason or (
                f"broke passing tests {regressed}" if regressed else "did not strictly improve score"
            )
            self.rejected_actions.append(
                f"Round {round_index}: Action [{action_summary.strip()[:220]}] -> REJECTED ({reason})."
            )
        return record

    def format_for_prompt(self, *, max_rounds: int = 4) -> str:
        if not self.rounds and not self.rejected_actions:
            return "No prior refinement rounds recorded yet (Round 1)."
        lines: list[str] = []
        for rec in self.rounds[-max_rounds:]:
            status = "ACCEPTED (Monotonic Improvement)" if rec.accepted else f"REJECTED & ROLLED BACK ({rec.rejection_reason})"
            lines.append(
                f"Round {rec.round_index} [temp={rec.temperature:.2f}, status={status}]:\n"
                f"  Thought: {rec.thought[:300]}\n"
                f"  Action:  {rec.action_summary[:260]}\n"
                f"  Result:  passed={len(rec.passed_tests)}, failed={len(rec.failed_tests)}, "
                f"newly_fixed={rec.newly_fixed_tests}, regressed={rec.regressed_tests}"
            )
        if self.rejected_actions:
            lines.append("\nDO NOT REPEAT THESE PREVIOUSLY REJECTED APPROACHES:")
            for item in self.rejected_actions[-4:]:
                lines.append(f"  - {item}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_score": list(self.best_score),
            "best_passed_tests": self.best_passed_tests,
            "rejected_actions": self.rejected_actions,
            "rounds": [r.to_dict() for r in self.rounds],
        }


def _tokenize_signature(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]{3,}", text.lower())
        if tok not in {"assert", "assertion", "error", "failed", "none", "true", "false", "test"}
    }


class SemanticPatternMemory:
    """Lightweight cross-task reflection memory storing generalized fix lessons (zero ground truth)."""

    def __init__(self, store_path: Path | None = None, *, max_entries: int = 200) -> None:
        self.store_path = store_path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        if self.store_path is not None and self.store_path.is_file():
            try:
                raw = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    self._entries = [e for e in raw if isinstance(e, dict)]
            except Exception:
                self._entries = []

    def lookup(self, failure_texts: Sequence[str], *, limit: int = 3) -> list[str]:
        query_tokens: set[str] = set()
        for txt in failure_texts:
            query_tokens |= _tokenize_signature(txt)
        if not query_tokens:
            return []

        with self._lock:
            scored: list[tuple[float, str]] = []
            for entry in self._entries:
                sig_tokens = set(entry.get("tokens", []))
                if not sig_tokens:
                    continue
                overlap = len(query_tokens & sig_tokens)
                if overlap == 0:
                    continue
                jaccard = overlap / max(1, len(query_tokens | sig_tokens))
                lesson = str(entry.get("lesson", "")).strip()
                if lesson:
                    scored.append((jaccard, lesson))
            scored.sort(key=lambda item: item[0], reverse=True)
            seen: set[str] = set()
            results: list[str] = []
            for _, lesson in scored:
                if lesson not in seen:
                    seen.add(lesson)
                    results.append(lesson)
                if len(results) >= limit:
                    break
            return results

    def record_success(self, failure_texts: Sequence[str], lesson: str) -> None:
        clean_lesson = " ".join(lesson.split()).strip()
        if not clean_lesson:
            return
        tokens: set[str] = set()
        for txt in failure_texts:
            tokens |= _tokenize_signature(txt)
        if not tokens:
            return

        with self._lock:
            for existing in self._entries:
                if existing.get("lesson") == clean_lesson:
                    existing_tokens = set(existing.get("tokens", []))
                    existing["tokens"] = sorted(existing_tokens | tokens)[:40]
                    existing["hits"] = int(existing.get("hits", 1)) + 1
                    break
            else:
                self._entries.append(
                    {
                        "tokens": sorted(tokens)[:40],
                        "lesson": clean_lesson[:320],
                        "hits": 1,
                    }
                )
            if len(self._entries) > self.max_entries:
                self._entries = sorted(
                    self._entries, key=lambda e: int(e.get("hits", 1)), reverse=True
                )[: self.max_entries]

            if self.store_path is not None:
                try:
                    self.store_path.parent.mkdir(parents=True, exist_ok=True)
                    self.store_path.write_text(
                        json.dumps(self._entries, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except Exception:
                    pass


@dataclass(frozen=True)
class AdaptiveTemperatureSchedule:
    """Role- and stagnation-aware temperature schedule for refinement agents."""

    thought_temperature: float = 0.0
    base_action_temperature: float = 0.1
    escalation_step: float = 0.15
    max_temperature: float = 0.45
    best_of_n_on_stagnation: int = 3

    def next_action_params(self, memory: RefinementMemory) -> tuple[float, int]:
        stalls = memory.consecutive_non_improving_rounds
        if stalls <= 0:
            return self.base_action_temperature, 1
        temp = min(
            self.max_temperature,
            round(self.base_action_temperature + stalls * self.escalation_step, 3),
        )
        return temp, max(1, self.best_of_n_on_stagnation)

