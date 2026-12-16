"""Unit tests for deterministic structural validator."""

import sys
import os
sys.path.insert(0, os.path.abspath("Agent Coder 2.0"))

import pytest
from structural_validator import validate_trajectory_structure, is_conversational_turn, user_requests_action

SAMPLE_SCHEMAS = [
    {
        "name": "cd",
        "description": "Change directory",
        "parameters": {
            "type": "object",
            "properties": {"folder": {"type": "string"}},
            "required": ["folder"]
        }
    },
    {
        "name": "mkdir",
        "description": "Create directory",
        "parameters": {
            "type": "object",
            "properties": {"dir_name": {"type": "string"}},
            "required": ["dir_name"]
        }
    },
    {
        "name": "tail",
        "description": "Display last lines",
        "parameters": {
            "type": "object",
            "properties": {
                "file_name": {"type": "string"},
                "lines": {"type": "integer"}
            },
            "required": ["file_name"]
        }
    }
]

def test_turn_count_mismatch():
    questions = [[{"role": "user", "content": "List files"}], [{"role": "user", "content": "Move files"}]]
    trajectory = [[{"ls": "{}"}]]  # 1 turn instead of 2
    findings = validate_trajectory_structure("test_1", questions, SAMPLE_SCHEMAS, trajectory)
    assert any(f["check"] == "turn_count" for f in findings)

def test_unexpected_empty_turn():
    questions = [[{"role": "user", "content": "Please create a new folder named workspace"}]]
    trajectory = [[]]  # 0 calls
    findings = validate_trajectory_structure("test_2", questions, SAMPLE_SCHEMAS, trajectory)
    assert any(f["check"] == "no_unexpected_empty_turn" for f in findings)

def test_conversational_turn_allows_empty():
    questions = [[{"role": "user", "content": "Thank you, that was very helpful!"}]]
    trajectory = [[]]  # 0 calls is expected
    findings = validate_trajectory_structure("test_3", questions, SAMPLE_SCHEMAS, trajectory)
    assert not any(f["check"] == "no_unexpected_empty_turn" for f in findings)

def test_invalid_tool_name():
    questions = [[{"role": "user", "content": "Run custom action"}]]
    trajectory = [[[{"unauthorized_tool": "{}"}]]]
    findings = validate_trajectory_structure("test_4", questions, SAMPLE_SCHEMAS, trajectory)
    assert any(f["check"] == "valid_tool_name" for f in findings)

def test_missing_required_parameter():
    questions = [[{"role": "user", "content": "Change folder"}]]
    trajectory = [[[{"cd": "{}"}]]]  # missing 'folder'
    findings = validate_trajectory_structure("test_5", questions, SAMPLE_SCHEMAS, trajectory)
    assert any(f["check"] == "schema_required_param" for f in findings)

def test_parameter_type_mismatch():
    questions = [[{"role": "user", "content": "Show last lines"}]]
    trajectory = [[[{"tail": '{"file_name": "log.txt", "lines": "twenty"}'}]]]  # lines should be int
    findings = validate_trajectory_structure("test_6", questions, SAMPLE_SCHEMAS, trajectory)
    assert any(f["check"] == "schema_param_type" for f in findings)

def test_valid_trajectory_passes():
    questions = [[{"role": "user", "content": "Create workspace and change directory"}]]
    trajectory = [[[{"mkdir": '{"dir_name": "workspace"}'}, {"cd": '{"folder": "workspace"}'}]]]
    findings = validate_trajectory_structure("test_7", questions, SAMPLE_SCHEMAS, trajectory)
    assert len(findings) == 0


def test_turn_emptied_by_patch_flagged():
    questions = [
        [{"role": "user", "content": "List files"}],
        [],
        [{"role": "user", "content": "Change folder"}],
    ]
    baseline = [
        [[{"ls": "{}"}]],
        [[{"ls": "{}"}]],
        [[{"cd": '{"folder": "workspace"}'}]],
    ]
    patched = [
        [[{"ls": "{}"}]],
        [],
        [[{"cd": '{"folder": "workspace"}'}]],
    ]
    findings = validate_trajectory_structure(
        "test_8",
        questions,
        SAMPLE_SCHEMAS,
        patched,
        baseline_trajectory=baseline,
    )
    assert any(f["check"] == "turn_emptied_by_patch" and f["turn_index"] == 1 for f in findings)


def test_holdout_turn_slot_preserved_in_property_context():
    from utils.bfcl_property_tests import build_property_context

    prompt_entry = {
        "id": "holdout_test",
        "question": [
            [{"role": "user", "content": "Find file"}],
            [],
            [{"role": "user", "content": "Inspect contents"}],
        ],
        "function": SAMPLE_SCHEMAS,
    }
    ctx = build_property_context(prompt_entry, {"result": [[], [], []]}, {})
    assert ctx["EXPECTED_TURN_COUNT"] == 3
    assert "Expected turn count: 3" in ctx["TASK_DESCRIPTION"]
    assert "2. [follow-up turn]" in ctx["TASK_DESCRIPTION"]
    assert "RUNTIME_AVAILABLE_TOOLS" in ctx


def test_unlocked_runtime_tool_deleted_flagged():
    questions = [[{"role": "user", "content": "Sort report"}]]
    baseline = [[[{"sort": '{"file_name": "report.txt"}'}]]]
    patched = [[[{"ls": '{"a": true}'}]]]
    findings = validate_trajectory_structure(
        "test_9",
        questions,
        SAMPLE_SCHEMAS,
        patched,
        baseline_trajectory=baseline,
        extra_allowed_tools={"sort"},
        baseline_error_calls=set(),
    )
    assert any(f["check"] == "unlocked_runtime_tool_deleted" for f in findings)


def test_identifier_corrupted_by_patch_flagged():
    contact_schema = [
        {
            "name": "add_contact",
            "parameters": {
                "type": "object",
                "properties": {"user_name": {"type": "string"}},
                "required": ["user_name"],
            },
        }
    ]
    questions = [[{"role": "user", "content": "Add Kelly and send her Total Score: 96"}]]
    baseline = [[[{"add_contact": '{"user_name": "Kelly"}'}]]]
    patched = [[[{"add_contact": '{"user_name": "Kelly Total Score: 96"}'}]]]
    findings = validate_trajectory_structure(
        "test_10",
        questions,
        contact_schema,
        patched,
        baseline_trajectory=baseline,
        baseline_error_calls=set(),
    )
    assert any(f["check"] == "identifier_corrupted_by_patch" for f in findings)


def test_tag_duplicated_into_content_flagged():
    post_schema = [
        {
            "name": "post_tweet",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "tags": {"type": "array"},
                },
                "required": ["content"],
            },
        }
    ]
    questions = [[{"role": "user", "content": "Post files with hashtag #fileshowcase"}]]
    baseline = [[[{"post_tweet": '{"content": "file1.txt, file2.txt", "tags": ["#fileshowcase"]}'}]]]
    patched = [[[{"post_tweet": '{"content": "file1.txt, file2.txt #fileshowcase", "tags": ["#fileshowcase"]}'}]]]
    findings = validate_trajectory_structure(
        "test_11",
        questions,
        post_schema,
        patched,
        baseline_trajectory=baseline,
        baseline_error_calls=set(),
    )
    assert any(f["check"] == "tag_duplicated_into_content" for f in findings)
