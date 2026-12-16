"""Unit tests for the dataset-independent monotonic Thought -> Action -> Result refinement system."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agents.bfcl_category_agent import BFCLCategoryAgent
from agents.bfcl_repair_agent import BFCLRepairAgent
from agents.negation_prober import (
    negate_value,
    probe_context_property_negations,
    probe_python_property_negations,
)
from agents.refinement_adapters import BFCLTrajectoryRefinementAdapter
from agents.refinement_engine import MonotonicRefinementEngine
from agents.refinement_memory import (
    AdaptiveTemperatureSchedule,
    RefinementMemory,
    SemanticPatternMemory,
)
from utils.bfcl_property_tests import build_property_context, run_property_test_suite


def test_negate_value_covers_common_types():
    assert ("boolean_negation", False) in negate_value(True)
    assert ("sign_negation", -10) in negate_value(10)
    assert ("zero_boundary", 0) in negate_value(10)
    assert ("negative_boundary", -1) in negate_value(0)
    assert ("numeric_str_negation", "-20") in negate_value("20")
    assert ("empty_string", "") in negate_value("hello")
    assert ("non_empty_string", "negated_input") in negate_value("")
    assert ("element_sign_negation", [-1, 2]) in negate_value([1, -2])
    assert ("empty_list", []) in negate_value([1, 2])


def test_property_suite_records_passed_and_failed_test_names():
    ctx_report = run_property_test_suite(
        (
            "from bfcl_property_context import CALLS\n"
            "def test_has_calls(): assert len(CALLS) == 1\n"
            "def test_bad_lines(): assert CALLS[0]['arguments'].get('lines') == 20\n"
        ),
        {
            "TASK_DESCRIPTION": "tail",
            "FORMAL_SPEC": {},
            "TOOL_SCHEMAS": [],
            "TRAJECTORY": [[[{"tail": '{"lines": 10}'}]]],
            "CALLS": [{"turn_index": 0, "step_index": 0, "tool_name": "tail", "arguments": {"lines": 10}}],
            "TEXT_RESPONSES": [],
        },
        python_executable=sys.executable,
        timeout_seconds=10,
    )
    assert ctx_report["passed_tests"] == ["test_has_calls"]
    assert ctx_report["failed_tests"] == ["test_bad_lines"]


def test_python_negation_prober_runs_same_property_on_negated_inputs():
    impl = "def abs_val(x):\n    return x if x > 0 else x\n"  # buggy for negative x
    prop_tests = (
        "from hypothesis import given, strategies as st, settings\n\n"
        "@settings(max_examples=15, deadline=1500)\n"
        "@given(x=st.integers(min_value=-50, max_value=50))\n"
        "def test_non_negative(x):\n"
        "    assert abs_val(x) >= 0\n"
    )
    probes = probe_python_property_negations(
        implementation=impl,
        test_source=prop_tests,
        failures=[
            {
                "test": "test_non_negative",
                "message": "AssertionError",
                "details": "Falsifying example: test_non_negative(\n    x=-1,\n)",
            }
        ],
        entry_point="abs_val",
        python_executable=sys.executable,
        timeout_seconds=10,
    )
    assert len(probes) == 1
    assert probes[0].test_name == "test_non_negative"
    assert probes[0].sensitivity == "input_sensitive"
    assert any(p.outcome == "PASSED" for p in probes[0].probes)


def test_context_negation_prober_detects_sensitivity():
    test_src = (
        "from bfcl_property_context import CALLS\n\n"
        "def test_schema_ok():\n"
        "    assert len(CALLS) == 1\n\n"
        "def test_positive_lines():\n"
        "    assert CALLS[0]['arguments']['lines'] > 0\n"
    )
    ctx = {
        "TASK_DESCRIPTION": "tail",
        "FORMAL_SPEC": {},
        "TOOL_SCHEMAS": [{"name": "tail", "parameters": {"required": ["lines"]}}],
        "TRAJECTORY": [[[{"tail": '{"lines": -5}'}]]],
        "CALLS": [{"turn_index": 0, "step_index": 0, "tool_name": "tail", "arguments": {"lines": -5}}],
        "TEXT_RESPONSES": [],
    }
    report = run_property_test_suite(
        test_src, ctx, python_executable=sys.executable, timeout_seconds=10
    )
    assert report["failed_tests"] == ["test_positive_lines"]

    probes = probe_context_property_negations(
        test_source=test_src,
        context=ctx,
        failures=report["failures"],
        python_executable=sys.executable,
        timeout_seconds=10,
    )
    assert len(probes) == 1
    assert probes[0].test_name == "test_positive_lines"
    assert probes[0].sensitivity == "input_sensitive"
    assert any(p.negated_value == 5 and p.outcome == "PASSED" for p in probes[0].probes)


def test_memory_and_temperature_escalation_on_regression(tmp_path: Path):
    schedule = AdaptiveTemperatureSchedule(
        thought_temperature=0.0,
        base_action_temperature=0.1,
        escalation_step=0.15,
        max_temperature=0.45,
        best_of_n_on_stagnation=3,
    )
    mem = RefinementMemory(
        initial_candidate="v0",
        initial_score=(1, -1, 0),
        initial_passed_tests=["test_a"],
    )
    assert schedule.next_action_params(mem) == (0.1, 1)

    mem.record_round(
        round_index=1,
        temperature=0.1,
        num_candidates=1,
        thought="Try aggressive edit",
        action_summary="edit_broke_a",
        candidate="v1_bad",
        passed_tests=["test_b"],
        failed_tests=["test_a"],
        score=(1, -1, 0),
        accepted=False,
        rejection_reason="regressed on ['test_a']",
    )
    assert mem.best_candidate == "v0"
    assert mem.consecutive_non_improving_rounds == 1
    assert schedule.next_action_params(mem) == (0.25, 3)
    assert "edit_broke_a" in mem.format_for_prompt()

    sem = SemanticPatternMemory(tmp_path / "patterns.json")
    sem.record_success(["AssertionError: negative input"], "Handle negative inputs with abs()")
    reloaded = SemanticPatternMemory(tmp_path / "patterns.json")
    lessons = reloaded.lookup(["negative input AssertionError"])
    assert lessons == ["Handle negative inputs with abs()"]


def test_bfcl_refinement_adapter_patches_and_verifies_monotonically():
    prompt_entry = {
        "id": "multi_turn_miss_param_1",
        "question": [[{"role": "user", "content": "Show the last 20 lines of log.txt."}]],
        "function": [
            {
                "name": "tail",
                "description": "Show last N lines",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {"type": "string"},
                        "lines": {"type": "integer"},
                    },
                    "required": ["file_name"],
                },
            }
        ],
    }
    initial_traj = [[[{"tail": '{"file_name": "log.txt", "lines": 10}'}]]]
    prop_code = (
        "from bfcl_property_context import CALLS\n\n"
        "def test_tool_exists():\n"
        "    assert CALLS and CALLS[0]['tool_name'] == 'tail'\n\n"
        "def test_exact_lines():\n"
        "    assert CALLS[0]['arguments'].get('lines') == 20\n"
    )
    formal_spec = {
        "operations": [
            {
                "operationName": "tail",
                "Precondition": "file_name provided",
                "Postcondition": "lines == 20",
            }
        ]
    }

    class FakeBFCLClient:
        def chat(self, *, messages, model, temperature, max_tokens):
            sys_msg = messages[0].content
            if "diagnostic classifier" in sys_msg.lower():
                return json.dumps({
                    "category": "multi_turn_base",
                    "confidence": "HIGH",
                    "reasoning": "User explicitly asked for 20 lines.",
                    "category_guidelines": "Match explicit user quantities.",
                })
            # Verify enriched inputs are present in repair prompt
            prompt = messages[-1].content
            assert "test_tool_exists" in prompt
            assert "Parameter-Negation Probe" in prompt
            return json.dumps({
                "thought": "Call #0 passed lines=10 instead of 20; test_tool_exists remains intact.",
                "analysis": [
                    {
                        "failure": "test_exact_lines",
                        "verdict": "REAL_BUG",
                        "evidence": "User explicitly asked for last 20 lines.",
                    }
                ],
                "patches": [
                    {
                        "call_id": 0,
                        "action": "modify",
                        "tool_name": "tail",
                        "patched_arguments": {"file_name": "log.txt", "lines": 20},
                    }
                ],
            })

    client = FakeBFCLClient()
    adapter = BFCLTrajectoryRefinementAdapter(
        prompt_entry=prompt_entry,
        formal_spec=formal_spec,
        property_test_code=prop_code,
        test_python=sys.executable,
        test_timeout_seconds=10,
        category_agent=BFCLCategoryAgent(client=client, model="fake"),
        repair_agent=BFCLRepairAgent(client=client, model="fake"),
    )
    engine = MonotonicRefinementEngine(max_rounds=2, enable_negation_probing=True)
    result = engine.run(initial_traj, adapter)

    assert result.improved is True
    assert result.rounds_executed == 1
    assert result.final_snapshot.is_clean is True
    repaired_args = json.loads(result.final_candidate[0][0][0]["tail"])
    assert repaired_args["lines"] == 20


def test_engine_rejects_extra_penalty_regression():
    from agents.refinement_engine import EvaluationSnapshot, ProposedAction

    class PenaltyAdapter:
        def evaluate(self, candidate: str) -> EvaluationSnapshot:
            if candidate == "broken_penalty":
                return EvaluationSnapshot(
                    passed_tests=["t1", "t2"],
                    failed_tests=[],
                    extra_penalty=1,
                )
            return EvaluationSnapshot(
                passed_tests=["t1"],
                failed_tests=["t2"],
                extra_penalty=0,
            )

        def probe_negations(self, candidate, snapshot):
            return []

        def propose_actions(self, *, candidate, snapshot, memory, negation_probes, semantic_lessons, temperature, num_candidates):
            return [
                ProposedAction(
                    thought="Satisfy t2 by breaking a runtime/structural invariant",
                    action_summary="introduce_penalty",
                    payload="broken_penalty",
                )
            ]

        def apply_action(self, candidate, action):
            return action.payload

    engine = MonotonicRefinementEngine(max_rounds=1, enable_negation_probing=False)
    result = engine.run("v0", PenaltyAdapter())

    assert result.improved is False
    assert result.final_candidate == "v0"
    assert len(result.memory.rounds) == 1
    assert result.memory.rounds[0].accepted is False
    assert "extra_penalty 0 -> 1" in result.memory.rounds[0].rejection_reason


def test_bfcl_mock_error_response_classifier():
    assert BFCLTrajectoryRefinementAdapter._is_mock_error_response('{"error": "bad path"}') is True
    assert BFCLTrajectoryRefinementAdapter._is_mock_error_response("Error during execution: boom") is True
    assert BFCLTrajectoryRefinementAdapter._is_mock_error_response("No errors found in file") is False
    assert BFCLTrajectoryRefinementAdapter._is_mock_error_response('{"status": "ok"}') is False


def test_format_property_feedback_surfaces_runtime_when_prop_passes():
    from agents.bfcl_repair_agent import format_property_feedback

    out = format_property_feedback(
        {"passed": True, "failures": []},
        extra_diagnostics={"mock_runtime_execution": "[turn 1 step 2 cd('temp')] No such file or directory"},
    )
    assert "mock_runtime_execution" in out
    assert "No such file or directory" in out


def test_bfcl_adapter_rerollout_recovers_truncated_trajectory():
    import sys

    prompt_entry = {
        "id": "reroll_test",
        "question": [
            [{"role": "user", "content": "Check dir"}],
            [{"role": "user", "content": "Show report"}],
        ],
        "function": [
            {"name": "ls", "description": "List", "parameters": {"type": "object", "properties": {}}},
            {"name": "cat", "description": "Read", "parameters": {"type": "object", "properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
        ],
    }
    prop_code = (
        "import bfcl_property_context as ctx\n"
        "def test_turns():\n"
        "    assert len(ctx.TRAJECTORY) == ctx.EXPECTED_TURN_COUNT\n"
        "def test_calls():\n"
        "    assert len(ctx.CALLS) >= 2\n"
    )

    class AbstainClient:
        def chat(self, *, messages, model, temperature, max_tokens, retries=3):
            content = messages[-1].content
            if "official BFCL multi-turn benchmark categories" in content:
                return json.dumps({
                    "category": "multi_turn_base",
                    "confidence": "HIGH",
                    "reasoning": "Simple",
                    "category_guidelines": "Complete all turns",
                })
            return json.dumps({
                "thought": "Truncated at turn 0; cannot patch missing turn statically.",
                "analysis": [{"failure": "test_turns", "verdict": "UNCLEAR", "evidence": "Truncated"}],
                "patches": [],
            })

    reroll_calls = []

    def fake_reroll(cand, fail_turn, hint):
        reroll_calls.append((len(cand), fail_turn, hint))
        return [
            [[{"ls": "{}"}]],
            [[{"cat": '{"file_name": "report.txt"}'}]],
        ]

    client = AbstainClient()
    adapter = BFCLTrajectoryRefinementAdapter(
        prompt_entry=prompt_entry,
        formal_spec={"operations": []},
        property_test_code=prop_code,
        test_python=sys.executable,
        test_timeout_seconds=10,
        category_agent=BFCLCategoryAgent(client=client, model="fake"),
        repair_agent=BFCLRepairAgent(client=client, model="fake"),
        rerollout_fn=fake_reroll,
    )
    engine = MonotonicRefinementEngine(max_rounds=1, enable_negation_probing=False)
    result = engine.run([[[{"ls": "{}"}]]], adapter)

    assert len(reroll_calls) == 1
    assert result.improved is True
    assert len(result.final_candidate) == 2
    assert result.final_snapshot.is_clean is True


def test_analyze_state_diff_issues_and_infer_fail_turn():
    prompt_entry = {
        "id": "state_diff_test",
        "question": [
            [{"role": "user", "content": "Check files and disk usage"}],
            [{"role": "user", "content": "Move log.txt into archive"}],
            [{"role": "user", "content": "Create a folder named backup"}],
        ],
    }
    trajectory = [
        [[{"ls": "{}"}, {"touch": '{"file_name": "list_files.txt"}'}]],
        [[{"cp": '{"source": "log.txt", "destination": "archive"}'}, {"rm": '{"file_name": "log.txt"}'}]],
        [[{"mkdir": '{"dir_name": "backup"}'}]],
    ]
    state_diff = [
        "GorillaFileSystem.added_file:list_files.txt",
        "GorillaFileSystem.removed_file:log.txt",
        "GorillaFileSystem.added_dir:backup",
    ]
    issues = BFCLTrajectoryRefinementAdapter.analyze_state_diff_issues(
        prompt_entry, trajectory, state_diff
    )
    checks = {(i["check"], i["turn_index"], i["target"]) for i in issues}
    assert ("unrequested_state_creation", 0, "list_files.txt") in checks
    assert ("unrequested_state_removal", 1, "log.txt") in checks
    assert not any(i["target"] == "backup" for i in issues)

    fail_t = BFCLTrajectoryRefinementAdapter.infer_fail_turn(
        trajectory,
        3,
        [],
        ["GorillaFileSystem.modified_file:log.txt"],
        [],
    )
    assert fail_t == 1
