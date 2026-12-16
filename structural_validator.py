"""Deterministic structural validator for BFCL multi-turn tool calling trajectories.

Enforces structural validity at inference time WITHOUT using any ground truth or LLM:
1. Turn count matches user question turns.
2. No unexpected empty turns (determined from conversation intent and schema availability).
3. Every tool invoked exists in the schemas available or standard environment API classes.
4. Schema compliance: required parameters present, types match, enums valid.
"""

from __future__ import annotations
import json
import re
from typing import Any

# Standard tools provided across BFCL multi-turn simulation classes
# (GorillaFileSystem, TwitterAPI, MessageAPI, MathAPI)
STANDARD_BFCL_TOOLS = {
    # GorillaFileSystem
    "cat", "cd", "cp", "diff", "du", "echo", "find", "grep", "ls", "mkdir", "mv",
    "pwd", "rm", "rmdir", "sort", "tail", "touch", "wc",
    # TwitterAPI
    "authenticate_twitter", "comment", "follow_user", "get_tweet", "get_tweet_comments",
    "get_user_stats", "get_user_tweets", "list_all_following", "mention", "post_tweet",
    "posting_get_login_status", "retweet", "search_tweets", "unfollow_user",
    # MessageAPI
    "send_message", "get_message", "list_messages", "delete_message", "get_unread_messages",
    # MathAPI
    "add", "subtract", "multiply", "divide", "power", "sqrt", "log", "factorial"
}

ACTION_VERB_PATTERNS = [
    r"\b(find|search|locate|look\s+for)\b",
    r"\b(list|show|display|view|ls|dir)\b",
    r"\b(create|make|mkdir|touch)\b",
    r"\b(move|mv|rename)\b",
    r"\b(copy|cp|duplicate)\b",
    r"\b(delete|remove|rm|rmdir)\b",
    r"\b(read|open|cat|tail|head)\b",
    r"\b(grep|filter|search\s+inside)\b",
    r"\b(sort|order)\b",
    r"\b(diff|compare)\b",
    r"\b(post|tweet|publish|tweet_post)\b",
    r"\b(send|message|email|notify)\b",
    r"\b(echo|write|append)\b",
    r"\b(calculate|math|compute|solve)\b",
]

CONVERSATIONAL_PATTERNS = [
    r"^(hi|hello|hey|good\s+morning|good\s+afternoon)\b",
    r"^(thanks|thank\s+you|appreciate\s+it)\b",
    r"^(got\s+it|understood|i\s+see|okay|ok|sure|no\s+problem)\b",
    r"^(goodbye|bye|have\s+a\s+good\s+day)\b",
]

def is_conversational_turn(text: str) -> bool:
    clean = text.strip().lower()
    for pat in CONVERSATIONAL_PATTERNS:
        if re.search(pat, clean):
            has_action = any(re.search(v_pat, clean) for v_pat in ACTION_VERB_PATTERNS)
            if not has_action:
                return True
    return False

def user_requests_action(text: str) -> bool:
    clean = text.strip().lower()
    return any(re.search(pat, clean) for pat in ACTION_VERB_PATTERNS)

def _extract_turn_calls(t_obj: Any) -> list[tuple[str, dict[str, Any]]]:
    """Extract normalized `(tool_name, args_dict)` pairs from one trajectory turn."""
    calls_in_turn: list[tuple[str, dict[str, Any]]] = []
    if not isinstance(t_obj, list):
        return calls_in_turn
    for step in t_obj:
        step_items = step if isinstance(step, list) else ([step] if isinstance(step, dict) else [])
        for call_obj in step_items:
            if not isinstance(call_obj, dict):
                continue
            for k, v in call_obj.items():
                args = v
                if isinstance(v, str):
                    try:
                        args = json.loads(v)
                    except Exception:
                        args = {"_raw": v}
                calls_in_turn.append((k, args if isinstance(args, dict) else {"_val": args}))
    return calls_in_turn


_IDENTIFIER_PARAM_NAMES = {
    "user_name",
    "contact_name",
    "username",
    "recipient",
    "recipient_name",
    "folder",
    "dir_name",
    "file_name",
}

_TAG_LIST_PARAM_NAMES = {"tags", "hashtags", "labels"}
_CONTENT_PARAM_NAMES = {"content", "message", "body", "text"}


def validate_trajectory_structure(
    task_id: str,
    question_turns: list[Any],
    tool_schemas: list[dict[str, Any]] | None,
    trajectory: list[Any] | None,
    baseline_trajectory: list[Any] | None = None,
    extra_allowed_tools: set[str] | None = None,
    baseline_error_calls: set[tuple[int, str]] | None = None,
) -> list[dict[str, Any]]:
    """Validate a multi-turn trajectory deterministically.
    
    Returns:
        list of findings: [{
            "task_id": str,
            "turn_index": int | None,
            "call_index": int | None,
            "check": str,
            "message": str
        }]
    """
    findings: list[dict[str, Any]] = []
    num_user_turns = len(question_turns)
    
    if not isinstance(trajectory, list):
        findings.append({
            "task_id": task_id,
            "turn_index": None,
            "call_index": None,
            "check": "turn_count",
            "message": f"Trajectory is not a list (got {type(trajectory).__name__})"
        })
        return findings

    num_gen_turns = len(trajectory)

    # Rule 1: Turn count matches user question turns
    if num_gen_turns != num_user_turns:
        findings.append({
            "task_id": task_id,
            "turn_index": None,
            "call_index": None,
            "check": "turn_count",
            "message": f"Trajectory turn count ({num_gen_turns}) does not match expected user turns ({num_user_turns})"
        })

    # Build schema lookup
    schema_map: dict[str, dict[str, Any]] = {}
    if isinstance(tool_schemas, list):
        for s in tool_schemas:
            if isinstance(s, dict) and "name" in s:
                schema_map[s["name"]] = s

    # Allowed tools = tools declared in schema + standard/runtime environment tools
    runtime_extra = set(extra_allowed_tools or set())
    unlocked_runtime_tools = runtime_extra - set(schema_map.keys())
    error_turn_tools = set(baseline_error_calls or set())
    allowed_tools = set(schema_map.keys()) | STANDARD_BFCL_TOOLS | runtime_extra

    max_turns = min(num_user_turns, num_gen_turns)
    for t_idx in range(max_turns):
        t_obj = trajectory[t_idx]
        user_turn_obj = question_turns[t_idx]

        user_text = ""
        if isinstance(user_turn_obj, list) and len(user_turn_obj) > 0:
            user_text = user_turn_obj[0].get("content", "")
        elif isinstance(user_turn_obj, dict):
            user_text = user_turn_obj.get("content", "")

        calls_in_turn = _extract_turn_calls(t_obj)

        # Rule 2a & 2b & 2c: Non-destructive patch guards against baseline trajectory
        if isinstance(baseline_trajectory, list) and t_idx < len(baseline_trajectory):
            baseline_calls = _extract_turn_calls(baseline_trajectory[t_idx])
            if len(calls_in_turn) == 0 and len(baseline_calls) > 0:
                findings.append({
                    "task_id": task_id,
                    "turn_index": t_idx,
                    "call_index": None,
                    "check": "turn_emptied_by_patch",
                    "message": (
                        f"Turn {t_idx} had {len(baseline_calls)} function call(s) before patching "
                        "and was collapsed to 0 calls"
                    ),
                })

            # Protect unlocked follow-up runtime tools (absent from Turn-0 schema, valid in runtime)
            if unlocked_runtime_tools:
                base_unlocked: dict[str, int] = {}
                cand_unlocked: dict[str, int] = {}
                for b_tool, _ in baseline_calls:
                    if b_tool in unlocked_runtime_tools and (t_idx, b_tool) not in error_turn_tools:
                        base_unlocked[b_tool] = base_unlocked.get(b_tool, 0) + 1
                for c_tool, _ in calls_in_turn:
                    if c_tool in unlocked_runtime_tools:
                        cand_unlocked[c_tool] = cand_unlocked.get(c_tool, 0) + 1
                for u_tool, b_count in base_unlocked.items():
                    if cand_unlocked.get(u_tool, 0) < b_count:
                        findings.append({
                            "task_id": task_id,
                            "turn_index": t_idx,
                            "call_index": None,
                            "check": "unlocked_runtime_tool_deleted",
                            "message": (
                                f"Unlocked follow-up tool '{u_tool}' in Turn {t_idx} executed cleanly "
                                f"and cannot be deleted solely because Turn-0 schemas omitted it"
                            ),
                        })

            # Guard against corrupting clean identifier/name parameters with message/score text
            if len(calls_in_turn) == len(baseline_calls):
                for c_idx, ((b_tool, b_args), (c_tool, c_args)) in enumerate(zip(baseline_calls, calls_in_turn)):
                    if b_tool != c_tool or (t_idx, b_tool) in error_turn_tools:
                        continue
                    for p_name, c_val in c_args.items():
                        b_val = b_args.get(p_name)
                        if not (isinstance(b_val, str) and isinstance(c_val, str)) or b_val == c_val:
                            continue
                        is_ident = p_name in _IDENTIFIER_PARAM_NAMES or p_name.endswith("_name")
                        if not is_ident:
                            continue
                        b_clean = ":" not in b_val and "\n" not in b_val and len(b_val.split()) <= 2
                        c_bloated = ":" in c_val or "\n" in c_val or len(c_val.split()) >= len(b_val.split()) + 2
                        if b_clean and c_bloated:
                            findings.append({
                                "task_id": task_id,
                                "turn_index": t_idx,
                                "call_index": c_idx,
                                "check": "identifier_corrupted_by_patch",
                                "message": (
                                    f"Identifier parameter '{p_name}' in '{c_tool}' Turn {t_idx} Call #{c_idx} "
                                    f"mutated from clean identifier '{b_val}' to bloated text '{c_val}'"
                                ),
                            })

                    # Guard against duplicating dedicated tag/label list tokens into content/message body
                    tag_tokens: list[str] = []
                    for tag_param in _TAG_LIST_PARAM_NAMES:
                        t_vals = c_args.get(tag_param)
                        if isinstance(t_vals, list):
                            tag_tokens.extend(str(t).strip() for t in t_vals if isinstance(t, str) and str(t).strip())
                    if tag_tokens:
                        for content_param in _CONTENT_PARAM_NAMES:
                            b_cont = b_args.get(content_param)
                            c_cont = c_args.get(content_param)
                            if not (isinstance(b_cont, str) and isinstance(c_cont, str)) or b_cont == c_cont:
                                continue
                            newly_added_tags = [
                                tok for tok in tag_tokens
                                if tok not in b_cont and tok in c_cont
                            ]
                            if newly_added_tags:
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "tag_duplicated_into_content",
                                    "message": (
                                        f"Dedicated tag token(s) {newly_added_tags} already present in tag parameter "
                                        f"were duplicated into '{content_param}' in '{c_tool}' Turn {t_idx} Call #{c_idx}"
                                    ),
                                })

        # Rule 2: No unexpected empty turn
        if len(calls_in_turn) == 0:
            is_conversational = is_conversational_turn(user_text)
            requests_action = user_requests_action(user_text)
            
            # An empty turn is flagged ONLY if:
            # 1. User explicitly requested an action
            # 2. It is not a purely conversational turn
            # 3. Applicable tools are available in the system
            if requests_action and not is_conversational and len(allowed_tools) > 0:
                findings.append({
                    "task_id": task_id,
                    "turn_index": t_idx,
                    "call_index": None,
                    "check": "no_unexpected_empty_turn",
                    "message": f"Turn {t_idx} produced 0 function calls despite actionable user prompt: '{user_text[:60]}...'"
                })

        # Rule 3 & 4: Tool names, required parameters, types, enum values
        for c_idx, (tool_name, arguments) in enumerate(calls_in_turn):
            # Rule 3: Tool exists in schema or standard environment tools
            if tool_name not in allowed_tools:
                findings.append({
                    "task_id": task_id,
                    "turn_index": t_idx,
                    "call_index": c_idx,
                    "check": "valid_tool_name",
                    "message": f"Tool '{tool_name}' in Turn {t_idx} Call #{c_idx} does not exist in available schemas"
                })
                continue

            # If tool is in schema_map, validate arguments
            if tool_name in schema_map:
                tool_def = schema_map[tool_name]
                params_def = tool_def.get("parameters", {})
                properties = params_def.get("properties", {})
                required_params = params_def.get("required", [])

                # Required params
                for req in required_params:
                    if req not in arguments:
                        findings.append({
                            "task_id": task_id,
                            "turn_index": t_idx,
                            "call_index": c_idx,
                            "check": "schema_required_param",
                            "message": f"Tool '{tool_name}' missing required parameter '{req}'"
                        })

                # Parameter types and enum
                for p_name, p_val in arguments.items():
                    if p_name.startswith("_"):
                        continue
                    if p_name in properties:
                        p_spec = properties[p_name]
                        p_type = p_spec.get("type")

                        if p_type in ("integer", "int"):
                            if not isinstance(p_val, int) or isinstance(p_val, bool):
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "schema_param_type",
                                    "message": f"Parameter '{p_name}' in '{tool_name}' expected integer, got {type(p_val).__name__}"
                                })
                        elif p_type in ("string", "str"):
                            if not isinstance(p_val, str):
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "schema_param_type",
                                    "message": f"Parameter '{p_name}' in '{tool_name}' expected string, got {type(p_val).__name__}"
                                })
                        elif p_type in ("boolean", "bool"):
                            if not isinstance(p_val, bool):
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "schema_param_type",
                                    "message": f"Parameter '{p_name}' in '{tool_name}' expected boolean, got {type(p_val).__name__}"
                                })
                        elif p_type in ("array", "list"):
                            if not isinstance(p_val, list):
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "schema_param_type",
                                    "message": f"Parameter '{p_name}' in '{tool_name}' expected array, got {type(p_val).__name__}"
                                })

                        if "enum" in p_spec:
                            allowed_enum = p_spec["enum"]
                            if p_val not in allowed_enum:
                                findings.append({
                                    "task_id": task_id,
                                    "turn_index": t_idx,
                                    "call_index": c_idx,
                                    "check": "schema_param_enum",
                                    "message": f"Parameter '{p_name}' in '{tool_name}' value '{p_val}' not in allowed enum {allowed_enum}"
                                })

    return findings
