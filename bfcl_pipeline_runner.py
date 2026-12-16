"""Run only BFCL's mock-backed multi-turn categories with the official evaluator."""



from __future__ import annotations



import argparse

import contextlib

import hashlib

import json

import os

import sys

import subprocess

import tempfile

import time

import re

import uuid

from dataclasses import dataclass

from copy import deepcopy

from pathlib import Path

from types import SimpleNamespace

from typing import Any, Callable



from openai import APIError
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import (
    ChatCompletionMessageToolCall,
    Function as ChatToolFunction,
)



from agents.bfcl_category_agent import BFCLCategoryAgent
from agents.bfcl_property_test_agent import BFCLPropertyTestAgent
from agents.bfcl_repair_agent import BFCLRepairAgent
from agents.refinement_adapters import BFCLTrajectoryRefinementAdapter
from agents.refinement_engine import MonotonicRefinementEngine
from agents.refinement_memory import AdaptiveTemperatureSchedule, SemanticPatternMemory

from config import AppConfig

from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (

    multi_turn_checker,

)

from bfcl_eval.model_handler.api_inference.openai_completion import (

    OpenAICompletionsHandler,

)

from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

from formal_spec.adapter import FormalSpecAdapter

from llm.client import LLMClientError, build_llm_client

from utils.bfcl_property_tests import build_property_context, run_property_test_suite

from utils.bfcl_json import json_safe_bfcl_value

from utils.gemini_compat import gemini_compatible_tools



from utils.terminal_progress import TerminalProgress





SUPPORTED_CATEGORIES = (

    "multi_turn_base",

    "multi_turn_miss_func",

    "multi_turn_miss_param",

    "multi_turn_long_context",

)



EVALUATOR_MODEL_IDENTIFIER = "agentcoder_bfcl"





@dataclass(frozen=True)

class BFCLFormalSpecProblem:

    task_id: str

    text: str

    entry_point: str = "bfcl_tool_trajectory"





class _QuietOutput:

    def write(self, value: str) -> int:

        return len(value)



    def flush(self) -> None:

        return None





class _ProgressOpenAIHandler(OpenAICompletionsHandler):

    def __init__(

        self,

        *,

        on_request,

        request_timeout: float,

        gemini_compatible: bool = False,

        **kwargs: Any,

    ) -> None:

        self.request_timeout = request_timeout

        super().__init__(**kwargs)

        self._on_request = on_request

        self._gemini_compatible = gemini_compatible



    def _build_client_kwargs(self) -> dict[str, Any]:

        kwargs = super()._build_client_kwargs()

        kwargs.update(timeout=self.request_timeout, max_retries=0)

        return kwargs



    def _query_FC(self, inference_data: dict[str, Any]):

        try:

            request_started = time.time()

            message = inference_data["message"]

            tools = inference_data["tools"]

            inference_data["inference_input_log"] = {

                "message": repr(message),

                "tools": tools,

            }

            kwargs = {

                "messages": self._apply_duplicate_error_circuit_breaker(message, tools),

                "model": self.model_name,

                "temperature": self.temperature,

            }

            if self._gemini_compatible:

                if tools:

                    kwargs["tools"] = gemini_compatible_tools(tools)

            elif tools:

                kwargs["tools"] = tools

            if "groq.com" in os.getenv("OPENAI_BASE_URL", "").lower() and "qwen" in self.model_name.lower():
                kwargs.setdefault("max_tokens", 800)

            max_attempts = 6

            for attempt in range(max_attempts):

                try:

                    response = self.client.chat.completions.create(**kwargs)

                    return response, time.time() - request_started

                except Exception as exc:

                    err_str = str(exc)

                    is_rate_limit = (

                        "429" in err_str

                        or "quota" in err_str.lower()

                        or "resource_exhausted" in err_str.lower()

                        or "rate" in err_str.lower()

                    )

                    is_transient_error = (

                        isinstance(exc, (TimeoutError, ConnectionError))

                        or "503" in err_str

                        or "502" in err_str

                        or "500" in err_str

                        or "504" in err_str

                        or "unavailable" in err_str.lower()

                        or "high demand" in err_str.lower()

                        or "internalservererror" in err_str.lower()

                        or "timed out" in err_str.lower()

                        or "timeout" in err_str.lower()

                        or "connection" in err_str.lower()

                    )

                    is_tool_validation_error = (
                        "tool_use_failed" in err_str.lower()
                        or "tool call validation failed" in err_str.lower()
                    )

                    if is_tool_validation_error:
                        recovered = self._recover_tool_validation_response(exc, err_str)
                        return recovered, time.time() - request_started

                    is_payload_too_large = (
                        "413" in err_str
                        or "request too large" in err_str.lower()
                    )
                    if is_payload_too_large and attempt < max_attempts - 1:
                        if "tools" in kwargs and kwargs["tools"]:
                            kwargs["tools"] = self._compact_tools_for_tpm(kwargs["tools"])
                        if attempt >= 1 and isinstance(kwargs.get("messages"), list):
                            trimmed_msgs = []
                            for m in kwargs["messages"]:
                                if isinstance(m, dict) and m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 400:
                                    m_copy = dict(m)
                                    m_copy["content"] = m["content"][:400] + "...[truncated]"
                                    trimmed_msgs.append(m_copy)
                                else:
                                    trimmed_msgs.append(m)
                            kwargs["messages"] = trimmed_msgs
                        time.sleep(2.0)
                        continue

                    if attempt < max_attempts - 1 and (is_rate_limit or is_transient_error):

                        if "output tokens per minute" in err_str.lower() or "otpm" in err_str.lower():
                            kwargs["max_tokens"] = min(int(kwargs.get("max_tokens", 800)), 600)
                            time.sleep(3.0)
                            continue

                        if is_rate_limit:

                            wait_seconds = self._parse_rate_limit_wait(exc, err_str)

                            print(

                                f"\n[Rate Limit] 429 hit during tool query. Waiting {wait_seconds:.1f}s before retry (attempt {attempt + 1}/{max_attempts})...",

                                flush=True,

                            )

                        else:

                            wait_seconds = min(5.0 * (attempt + 1), 30.0)

                            print(

                                f"\n[Temporary Demand Spike] 503/server spike during tool query. Waiting {wait_seconds:.1f}s before retry (attempt {attempt + 1}/{max_attempts})...",

                                flush=True,

                            )

                        time.sleep(wait_seconds)

                    else:

                        raise

        finally:

            self._on_request()

    @staticmethod
    def _parse_rate_limit_wait(exc: Exception, err_str: str) -> float:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) or {}
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(1.0, float(retry_after) + 1.0)
            except (TypeError, ValueError):
                pass
        match = re.search(
            r"(?:retry|try\s+again)(?:\s+in|\s*delay['\":\s]+)\s*(\d+(?:\.\d+)?)\s*(ms|s)?",
            err_str,
            re.IGNORECASE,
        )
        if match:
            val = float(match.group(1))
            if (match.group(2) or "").lower() == "ms":
                val = val / 1000.0
            return min(65.0, max(1.0, val + 1.5))
        return 20.0

    @staticmethod
    def _compact_tools_for_tpm(tools_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compacted = deepcopy(tools_list)
        for item in compacted:
            fn = item.get("function", item) if isinstance(item, dict) else None
            if not isinstance(fn, dict):
                continue
            if "description" in fn and isinstance(fn["description"], str):
                fn["description"] = fn["description"][:80]
            params = fn.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("properties"), dict):
                for p_spec in params["properties"].values():
                    if isinstance(p_spec, dict) and isinstance(p_spec.get("description"), str):
                        p_spec["description"] = p_spec["description"][:60]
        return compacted

    @staticmethod
    def _recover_tool_validation_response(exc: Exception, err_str: str) -> Any:
        """Convert Groq/provider 400 tool_use_failed into a recoverable ChatCompletion."""
        failed_gen = ""
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            err_obj = body.get("error", body)
            if isinstance(err_obj, dict):
                failed_gen = str(err_obj.get("failed_generation", "") or "")

        tool_calls: list[ChatCompletionMessageToolCall] = []
        if failed_gen:
            # Pattern 1: <function=name>{...}</function> or <function=name({...})</function>
            m_tag = re.search(
                r"<function=([A-Za-z0-9_.-]+)\s*>?\s*(\{.*\})\s*(?:</function>|$)",
                failed_gen,
                re.DOTALL,
            )
            if m_tag:
                t_name = m_tag.group(1).strip()
                raw_args = m_tag.group(2).strip()
                try:
                    args_json = json.dumps(json.loads(raw_args))
                except Exception:
                    args_json = raw_args
                tool_calls.append(
                    ChatCompletionMessageToolCall(
                        id=f"recovered_{int(time.time() * 1000)}",
                        type="function",
                        function=ChatToolFunction(name=t_name, arguments=args_json),
                    )
                )
            else:
                # Pattern 2: JSON object {"name": "...", "arguments": ...}
                m_json = re.search(r"\{.*\}", failed_gen, re.DOTALL)
                if m_json:
                    try:
                        obj = json.loads(m_json.group(0))
                        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                            raw_args = obj.get("arguments", {})
                            args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                            tool_calls.append(
                                ChatCompletionMessageToolCall(
                                    id=f"recovered_{int(time.time() * 1000)}",
                                    type="function",
                                    function=ChatToolFunction(name=obj["name"], arguments=args_json),
                                )
                            )
                    except Exception:
                        pass

        if tool_calls:
            msg = ChatCompletionMessage(role="assistant", content=None, tool_calls=tool_calls)
        else:
            msg = ChatCompletionMessage(
                role="assistant",
                content=f"[Tool validation fallback: {err_str[:220]}]",
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
        )

    @staticmethod
    def _apply_duplicate_error_circuit_breaker(
        messages: list[Any],
        tools: list[Any] | None = None,
    ) -> list[Any]:
        """Inject a schema-grounded hint on the latest tool message when errors repeat."""
        if not isinstance(messages, list) or not messages:
            return messages

        turn_tool_errors: list[tuple[int, str]] = []
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            if role == "user":
                break
            if role != "tool":
                continue
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
            text = str(content or "").strip()
            is_err = text.lower().startswith(("error", "invalid", "exception"))
            if not is_err and text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict) and parsed.get("error"):
                        is_err = True
                except Exception:
                    pass
            if is_err:
                turn_tool_errors.append((idx, text))

        if len(turn_tool_errors) < 2:
            return messages
        turn_tool_errors.reverse()
        repeated = turn_tool_errors[-1][1] == turn_tool_errors[-2][1]
        if not (repeated or len(turn_tool_errors) >= 3):
            return messages

        last_err_idx, last_err_text = turn_tool_errors[-1]
        if "[Runtime Guard:" in last_err_text:
            return messages

        # Extract compact parameter hints for any tools mentioned in the last assistant step
        schema_hints: list[str] = []
        tool_map: dict[str, str] = {}
        for t in (tools or []):
            fn = t.get("function", t) if isinstance(t, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                params = fn.get("parameters", {}).get("properties", {})
                p_list = ", ".join(params.keys()) if isinstance(params, dict) else ""
                desc = str(fn.get("description", "") or "")[:120]
                tool_map[str(fn["name"])] = f"{fn['name']}({p_list}): {desc}"

        for idx in range(last_err_idx - 1, -1, -1):
            msg = messages[idx]
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            if role == "user":
                break
            if role == "assistant":
                t_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
                if t_calls:
                    for tc in t_calls:
                        fn_obj = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
                        fn_name = fn_obj.get("name") if isinstance(fn_obj, dict) else getattr(fn_obj, "name", None)
                        if fn_name and str(fn_name) in tool_map:
                            schema_hints.append(tool_map[str(fn_name)])
                break

        hint = (
            "\n[Runtime Guard: Repeated tool errors detected in this turn. Do NOT repeat the same "
            "failing call or path, and do NOT create unrequested files/directories. Adjust working directory "
            "or target arguments using earlier outputs and schema constraints"
            + (f" ({'; '.join(schema_hints[:2])})" if schema_hints else "")
            + ", or answer the user directly without extra retries.]"
        )
        patched = list(messages)
        orig_msg = patched[last_err_idx]
        if isinstance(orig_msg, dict):
            msg_copy = dict(orig_msg)
            msg_copy["content"] = f"{msg_copy.get('content', '')}{hint}"
            patched[last_err_idx] = msg_copy
        return patched


class _ReplaySeededHandler(_ProgressOpenAIHandler):
    """Replays clean prefix turns deterministically and runs live inference from `fail_turn`."""

    def __init__(
        self,
        *,
        prefix_turns: list[Any],
        fail_turn: int,
        feedback_hint: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._prefix_turns = prefix_turns
        self._fail_turn = max(0, int(fail_turn))
        self._feedback_hint = feedback_hint.strip()
        self._replay_turn_idx = -1
        self._replay_step_idx = 0

    def _inject_hint(self, turn_message: list[dict]) -> list[dict]:
        copied = deepcopy(turn_message)
        if self._replay_turn_idx == self._fail_turn and self._feedback_hint and copied:
            last_msg = copied[-1]
            if isinstance(last_msg, dict) and last_msg.get("role") == "user":
                last_msg["content"] = (
                    f"{last_msg.get('content', '')}\n\n"
                    f"[Recovery Context from Prior Attempt: {self._feedback_hint} "
                    "Execute every requested tool action cleanly from the current Turn's state (do NOT assume "
                    "actions from the prior failed attempt already completed), and avoid repeating invalid paths "
                    "or creating unrequested directories.]"
                )
        return copied

    def add_first_turn_message_FC(self, inference_data: dict, first_turn_message: list[dict]) -> dict:
        self._replay_turn_idx = 0
        self._replay_step_idx = 0
        return super().add_first_turn_message_FC(inference_data, self._inject_hint(first_turn_message))

    def _add_next_turn_user_message_FC(self, inference_data: dict, user_message: list[dict]) -> dict:
        self._replay_turn_idx += 1
        self._replay_step_idx = 0
        return super()._add_next_turn_user_message_FC(inference_data, self._inject_hint(user_message))

    def _query_FC(self, inference_data: dict[str, Any]):
        if self._replay_turn_idx < self._fail_turn and self._replay_turn_idx < len(self._prefix_turns):
            turn_steps = self._prefix_turns[self._replay_turn_idx]
            if isinstance(turn_steps, list) and self._replay_step_idx < len(turn_steps):
                step = turn_steps[self._replay_step_idx]
                self._replay_step_idx += 1
                if isinstance(step, list):
                    tool_calls: list[ChatCompletionMessageToolCall] = []
                    for c_i, call_obj in enumerate(step):
                        if not isinstance(call_obj, dict):
                            continue
                        for fn_name, raw_args in call_obj.items():
                            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                            tool_calls.append(
                                ChatCompletionMessageToolCall(
                                    id=f"replay_t{self._replay_turn_idx}_s{self._replay_step_idx}_{c_i}",
                                    type="function",
                                    function=ChatToolFunction(name=str(fn_name), arguments=args_str),
                                )
                            )
                    if tool_calls:
                        msg = ChatCompletionMessage(role="assistant", content=None, tool_calls=tool_calls)
                        return (
                            SimpleNamespace(
                                choices=[SimpleNamespace(message=msg)],
                                usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
                            ),
                            0.0,
                        )
                text = step if isinstance(step, str) else "Proceeding."
                msg = ChatCompletionMessage(role="assistant", content=text, tool_calls=None)
                return (
                    SimpleNamespace(
                        choices=[SimpleNamespace(message=msg)],
                        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
                    ),
                    0.0,
                )
            msg = ChatCompletionMessage(role="assistant", content="Done.", tool_calls=None)
            return (
                SimpleNamespace(
                    choices=[SimpleNamespace(message=msg)],
                    usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0),
                ),
                0.0,
            )
        return super()._query_FC(inference_data)


def build_bfcl_rerollout_fn(
    handler: _ProgressOpenAIHandler,
    prompt_entry: dict[str, Any],
) -> Callable[[list[Any], int, str], list[Any]]:
    """Build a closed-loop turn re-rollout callback using `handler` and public `prompt_entry`."""

    def _rerollout(prefix_trajectory: list[Any], fail_turn: int, feedback_hint: str) -> list[Any]:
        try:
            from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
        except ImportError:
            return prefix_trajectory

        reroll_id = f"{handler.model_name}_reroll_{uuid.uuid4().hex[:8]}"
        replay_handler = _ReplaySeededHandler(
            prefix_turns=deepcopy(prefix_trajectory),
            fail_turn=fail_turn,
            feedback_hint=feedback_hint,
            model_name=handler.model_name,
            temperature=handler.temperature,
            registry_name=reroll_id,
            is_fc_model=True,
            request_timeout=handler.request_timeout,
            gemini_compatible=handler._gemini_compatible,
            on_request=handler._on_request,
        )
        task_id = str(prompt_entry.get("id", "bfcl_task"))
        involved_classes = prompt_entry.get("involved_classes", []) or []
        try:
            new_res, _ = replay_handler.inference(
                deepcopy(prompt_entry),
                include_input_log=False,
                exclude_state_log=True,
            )
            return new_res if isinstance(new_res, list) else prefix_trajectory
        finally:
            for class_name in involved_classes:
                inst_name = re.sub(
                    r"[-./]",
                    "_",
                    f"{replay_handler.model_name_underline_replaced}_{task_id}_{class_name}_instance",
                )
                multi_turn_utils.__dict__.pop(inst_name, None)

    return _rerollout





class _ProgressLLMClient:

    def __init__(self, client: Any, on_request) -> None:

        self._client = client

        self._on_request = on_request
        self._last_call = 0.0



    def chat(self, **kwargs: Any) -> str:

        elapsed = time.monotonic() - self._last_call
        if elapsed < 4.0:
            time.sleep(4.0 - elapsed)
        self._last_call = time.monotonic()
        self._on_request()

        return self._client.chat(**kwargs)





def _write_json(path: Path, payload: Any) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:

        with tempfile.NamedTemporaryFile(

            mode="w",

            encoding="utf-8",

            dir=path.parent,

            prefix=f".{path.name}.",

            suffix=".tmp",

            delete=False,

        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            json.dump(payload, temporary_file, indent=2, ensure_ascii=False)

            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:

        if temporary_path is not None and temporary_path.exists():

            temporary_path.unlink()





def _write_text(path: Path, content: str) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:

        with tempfile.NamedTemporaryFile(

            mode="w",

            encoding="utf-8",

            dir=path.parent,

            prefix=f".{path.name}.",

            suffix=".tmp",

            delete=False,

        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            temporary_file.write(content)

            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:

        if temporary_path is not None and temporary_path.exists():

            temporary_path.unlink()





def _fingerprint(entry: dict[str, Any]) -> str:

    serialized = json.dumps(entry, sort_keys=True, ensure_ascii=False)

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()





def _read_cached_artifact(

    path: Path,

    expected_id: str,

    fingerprint: str,

) -> dict[str, Any] | None:

    if not path.is_file():

        return None

    cached = json.loads(path.read_text(encoding="utf-8"))

    if (

        not isinstance(cached, dict)

        or cached.get("id") != expected_id

        or cached.get("input_fingerprint") != fingerprint

    ):

        return None

    return cached





def _formal_spec_problem(prompt_entry: dict[str, Any]) -> BFCLFormalSpecProblem:

    question_turns = prompt_entry.get("question", [])

    user_turns = []

    for turn in question_turns:

        if isinstance(turn, list):

            turn_contents = [

                message.get("content", "")

                for message in turn

                if isinstance(message, dict) and message.get("role") == "user"

            ]

            user_turns.append(" ".join(turn_contents) if turn_contents else "[follow-up turn]")

        else:

            user_turns.append("[follow-up turn]")

    def _compact_params(params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            return {}
        props = params.get("properties", {})
        compact_props = {}
        if isinstance(props, dict):
            for p_name, p_spec in props.items():
                if not isinstance(p_spec, dict):
                    compact_props[p_name] = p_spec
                    continue
                entry = {k: v for k, v in p_spec.items() if k != "description"}
                desc = str(p_spec.get("description", "") or "")
                if desc:
                    entry["description"] = desc[:90]
                compact_props[p_name] = entry
        out = {k: v for k, v in params.items() if k != "properties"}
        if compact_props:
            out["properties"] = compact_props
        return out

    tool_schemas = [

        {

            "name": function.get("name"),

            "description": str(function.get("description", "") or "")[:100],

            "parameters": _compact_params(function.get("parameters", {})),

        }

        for function in prompt_entry.get("function", [])

        if isinstance(function, dict)

    ]

    text = (

        f"Expected turn count: {len(question_turns)}\n"

        + "User conversation turns:\n"

        + "\n".join(f"{index + 1}. {message}" for index, message in enumerate(user_turns))

        + "\n\nAvailable tool schemas:\n"

        + json.dumps(tool_schemas, ensure_ascii=False, separators=(",", ":"))

    )

    return BFCLFormalSpecProblem(task_id=prompt_entry["id"], text=text)





def _read_cached_result(path: Path, expected_id: str, fingerprint: str) -> dict[str, Any] | None:

    if not path.is_file():

        return None

    cached = json.loads(path.read_text(encoding="utf-8"))

    if (

        not isinstance(cached, dict)

        or cached.get("id") != expected_id

        or cached.get("input_fingerprint") != fingerprint

        or not isinstance(cached.get("result"), list)

    ):

        return None

    return cached





def _official_multi_turn_entry_valid(

    handler: OpenAICompletionsHandler,

    model_result: dict[str, Any],

    prompt_entry: dict[str, Any],

    possible_answer: dict[str, Any],

    model_name: str,

    category: str,

) -> tuple[bool, dict[str, Any] | None]:

    """Apply BFCL's official multi-turn decode and trajectory checker to one entry."""

    raw_turns = model_result.get("result")

    gold_turns = possible_answer["ground_truth"]

    if not isinstance(raw_turns, list) or len(raw_turns) != len(gold_turns):

        return False, {

            "id": model_result.get("id"),

            "error": "BFCL model response turns do not match the expected trajectory length.",

            "model_turn_count": len(raw_turns) if isinstance(raw_turns, list) else None,

            "expected_turn_count": len(gold_turns),

        }



    decoded_turns: list[list[list[str]]] = []

    for raw_turn in raw_turns:

        decoded_steps: list[list[str]] = []

        for raw_step in raw_turn:

            try:

                decoded = handler.decode_execute(raw_step, has_tool_call_tag=False)

            except Exception:

                continue

            if decoded and not (len(decoded) == 1 and not decoded[0]):

                decoded_steps.append(decoded)

        decoded_turns.append(decoded_steps)



    result = multi_turn_checker(

        decoded_turns,

        gold_turns,

        prompt_entry,

        category,

        model_name,

    )

    if result.get("valid"):

        return True, None

    return False, json_safe_bfcl_value({

        "id": model_result.get("id"),

        "error": result,

    })





def run(

    *,

    categories: list[str],

    limit: int | None,

    model: str,

    output_dir: Path,

    resume: bool,

    formal_spec_model: str,

    property_test_model: str,

    test_python: str,

    test_timeout_seconds: int,

    enable_repair: bool = False,

    repair_model: str | None = None,

    repair_rounds: int | None = None,

) -> None:

    if not os.environ.get("OPENAI_API_KEY"):

        raise RuntimeError("OPENAI_API_KEY was not forwarded to the BFCL environment.")

    if not categories or any(category not in SUPPORTED_CATEGORIES for category in categories):

        raise ValueError(f"BFCL categories must be selected from {SUPPORTED_CATEGORIES}.")

    if limit is not None and limit < 1:

        raise ValueError("--limit must be greater than zero.")

    if test_timeout_seconds < 1:

        raise ValueError("--test-timeout-seconds must be greater than zero.")

    try:

        pytest_check = subprocess.run(

            [test_python, "-m", "pytest", "--version"],

            capture_output=True,

            text=True,

            timeout=15,

            check=False,

        )

    except (OSError, subprocess.TimeoutExpired) as exc:

        raise RuntimeError(

            f"Unable to verify pytest with test interpreter {test_python}: {exc}"

        ) from exc

    if pytest_check.returncode:

        raise RuntimeError(

            f"pytest is unavailable in test interpreter {test_python}: "

            f"{pytest_check.stderr.strip() or pytest_check.stdout.strip()}"

        )



    prompts_by_category: dict[str, list[dict[str, Any]]] = {}

    for category in categories:

        prompts_by_category[category] = load_dataset_entry(

            category,

            include_prereq=False,

            include_language_specific_hint=False,

        )

    progress = TerminalProgress(

        total=sum(

            len(prompts[:limit]) if limit is not None else len(prompts)

            for prompts in prompts_by_category.values()

        ),

        label=categories[0],

    )



    handler: OpenAICompletionsHandler

    config = AppConfig()

    llm_client = _ProgressLLMClient(

        build_llm_client(config),

        on_request=lambda: progress.record_request(),

    )

    handler = _ProgressOpenAIHandler(

        model_name=model,

        temperature=0,

        registry_name=model,

        is_fc_model=True,

        request_timeout=config.request_timeout_seconds,

        gemini_compatible=(

            "generativelanguage.googleapis.com" in config.kilo_base_url.lower()

        ),

        on_request=lambda: progress.record_request(),

    )

    output_dir.mkdir(parents=True, exist_ok=True)

    status_path = output_dir / "bfcl_run_status.json"

    run_state: dict[str, Any] = {

        "status": "running",

        "model": model,

        "formal_spec_model": formal_spec_model,

        "property_test_model": property_test_model,

        "categories": categories,

        "limit_per_category": limit,

        "total_tasks": progress.total,

    }



    def save_run_state(**updates: Any) -> None:

        run_state.update(updates)

        _write_json(status_path, run_state)



    save_run_state()



    for category_index, category in enumerate(categories):

        # The generation phase loads prompt entries only. Gold trajectories are

        # intentionally not loaded until every selected prompt has a saved result.

        if category_index:

            progress.set_label(category)

        all_prompts = prompts_by_category[category]

        prompts = all_prompts[:limit] if limit is not None else all_prompts

        category_dir = output_dir / category

        results_dir = category_dir / "responses"

        result_entries: list[dict[str, Any]] = []

        response_files: dict[str, str] = {}

        response_reused: dict[str, bool] = {}

        generation_durations: dict[str, float] = {}



        for prompt_entry in prompts:

            test_id = prompt_entry["id"]

            save_run_state(category=category, task_id=test_id, stage="response_generation")

            progress.begin_task(test_id)

            generation_started = time.monotonic()

            input_fingerprint = _fingerprint(

                {"category": category, "model": model, "prompt": prompt_entry}

            )

            task_path = results_dir / f"{hashlib.sha256(test_id.encode('utf-8')).hexdigest()}.json"

            try:

                result_entry = (

                    _read_cached_result(task_path, test_id, input_fingerprint)

                    if resume

                    else None

                )

            except json.JSONDecodeError as exc:

                print(

                    f"Ignoring unreadable response checkpoint {task_path}: {exc}",

                    flush=True,

                )

                result_entry = None

            if result_entry is None:

                with contextlib.redirect_stdout(_QuietOutput()):

                    model_result, metadata = handler.inference(

                        deepcopy(prompt_entry),

                        include_input_log=False,

                        exclude_state_log=True,

                    )

                result_entry = {

                    "id": test_id,

                    "result": model_result,

                    "inference_log": metadata.get("inference_log", ""),

                    "input_fingerprint": input_fingerprint,

                }

                _write_json(task_path, result_entry)

                status = "saved"

            else:

                status = "reused"

            generation_durations[test_id] = (

                max(0.0, time.monotonic() - generation_started)

                if status == "saved"

                else 0.0

            )

            response_reused[test_id] = status == "reused"

            result_entries.append(result_entry)

            response_files[test_id] = task_path.name

        # The evaluator-only gold loader is reached after the last solver call.

        ordered_prompts = prompts

        possible_answers = load_ground_truth_entry(category)

        if len(possible_answers) != len(all_prompts):

            raise ValueError(

                f"BFCL prompt/gold counts differ for {category}: "

                f"{len(all_prompts)} prompts and {len(possible_answers)} gold entries."

            )

        ordered_answers = possible_answers[:len(result_entries)]

        official_model_results = [

            {

                key: value

                for key, value in result_entry.items()

                if key != "input_fingerprint"

            }

            for result_entry in result_entries

        ]

        failures = []

        formal_spec_failures = []

        property_test_failures = []

        correct_count = 0

        formal_spec_count = 0

        property_test_count = 0

        pipeline_passed_count = 0

        task_results = []

        for model_result, prompt_entry, possible_answer in zip(

            official_model_results,

            ordered_prompts,

            ordered_answers,

        ):

            test_id = prompt_entry["id"]

            progress.begin_task(

                test_id,

                prior_elapsed_seconds=generation_durations.get(test_id, 0.0),

            )

            task_started = time.monotonic()

            save_run_state(category=category, task_id=test_id, stage="formal_specification")

            formal_problem = _formal_spec_problem(prompt_entry)

            task_dir = (

                category_dir

                / "analysis"

                / hashlib.sha256(test_id.encode("utf-8")).hexdigest()

            )

            formal_spec_path = task_dir / "formal_spec.json"

            formal_spec_meta_path = task_dir / "formal_spec_metadata.json"

            spec_fingerprint = _fingerprint(

                {

                    "task": formal_problem.text,

                    "formal_spec_model": formal_spec_model,

                    "formal_spec_version": 2,

                }

            )

            cached_spec = None

            if resume:

                try:

                    cached_spec = _read_cached_artifact(

                        formal_spec_meta_path,

                        test_id,

                        spec_fingerprint,

                    )

                except json.JSONDecodeError as exc:

                    print(

                        f"Ignoring unreadable formal-spec checkpoint "

                        f"{formal_spec_meta_path}: {exc}",

                        flush=True,

                    )

            if cached_spec is not None and cached_spec.get("validation_status") not in {

                "validated",

                "validated_after_repair",

            }:

                cached_spec = None

            if cached_spec is not None and not formal_spec_path.is_file():

                cached_spec = None

            if cached_spec is not None:

                try:

                    formal_spec = json.loads(

                        formal_spec_path.read_text(encoding="utf-8")

                    )

                except json.JSONDecodeError as exc:

                    print(

                        f"Ignoring unreadable formal spec {formal_spec_path}: {exc}",

                        flush=True,

                    )

                    cached_spec = None

                else:

                    if not isinstance(formal_spec, dict):

                        print(

                            f"Ignoring non-object formal spec {formal_spec_path}",

                            flush=True,

                        )

                        cached_spec = None

            if cached_spec is not None:

                formal_spec_status = str(cached_spec.get("validation_status", "failed"))

            else:

                formal_result = FormalSpecAdapter(

                    client=llm_client,

                    config=config,

                ).generate(formal_problem, model=formal_spec_model)

                formal_spec = formal_result.formal_spec

                formal_spec_status = formal_result.validation_status

                _write_json(formal_spec_path, formal_spec)

                _write_json(

                    formal_spec_meta_path,

                    {

                        "id": test_id,

                        "input_fingerprint": spec_fingerprint,

                        "validation_status": formal_spec_status,

                        "validation_errors": (

                            formal_result.result.artifacts.validation_errors

                        ),

                        "refinement_attempts": (

                            formal_result.result.artifacts.refinement_attempts

                        ),

                    },

                )

            formal_spec_valid = formal_spec_status in {

                "validated",

                "validated_after_repair",

            }

            if formal_spec_valid:

                formal_spec_count += 1

            else:

                formal_spec_failures.append(

                    {

                        "id": test_id,

                        "validation_status": formal_spec_status,

                    }

                )



            property_tests_path = task_dir / "property_tests.py"

            property_meta_path = task_dir / "property_tests_metadata.json"

            save_run_state(category=category, task_id=test_id, stage="property_test_generation")

            property_fingerprint = _fingerprint(

                {

                    "spec_fingerprint": spec_fingerprint,

                    "property_test_model": property_test_model,

                    "property_test_prompt_version": 4,

                }

            )

            cached_property = None

            if resume:

                try:

                    cached_property = _read_cached_artifact(

                        property_meta_path,

                        test_id,

                        property_fingerprint,

                    )

                except json.JSONDecodeError as exc:

                    print(

                        f"Ignoring unreadable pytest checkpoint "

                        f"{property_meta_path}: {exc}",

                        flush=True,

                    )

            if (

                cached_property is not None

                and property_tests_path.is_file()

                and isinstance(cached_property.get("code"), str)

                and property_tests_path.read_text(encoding="utf-8")

                == cached_property["code"]

            ):

                property_test_code = property_tests_path.read_text(encoding="utf-8")

            else:

                generated_tests = BFCLPropertyTestAgent(

                    client=llm_client,

                    model=property_test_model,

                ).generate(

                    task_text=formal_problem.text,

                    formal_spec=formal_spec,

                )

                property_test_code = generated_tests.code

                _write_text(property_tests_path, property_test_code)

                _write_json(

                    property_meta_path,

                    {

                        "id": test_id,

                        "input_fingerprint": property_fingerprint,

                        "code": property_test_code,

                        "model": generated_tests.model,

                    },

                )



            response_fingerprint = _fingerprint(

                {"result": model_result.get("result")}

            )

            property_result_fingerprint = _fingerprint(

                {

                    "response_fingerprint": response_fingerprint,

                    "property_fingerprint": property_fingerprint,

                    "source": property_test_code,

                }

            )

            property_result_path = task_dir / "property_test_results.json"

            cached_property_result = None

            if resume:

                try:

                    cached_property_result = _read_cached_artifact(

                        property_result_path,

                        test_id,

                        property_result_fingerprint,

                    )

                except json.JSONDecodeError as exc:

                    print(

                        f"Ignoring unreadable pytest result checkpoint "

                        f"{property_result_path}: {exc}",

                        flush=True,

                    )

            if (

                cached_property_result is not None

                and isinstance(cached_property_result.get("report"), dict)

            ):

                property_report = cached_property_result["report"]

            else:

                cached_property_result = None

            if cached_property_result is None:

                save_run_state(category=category, task_id=test_id, stage="property_test_execution")

                property_report = run_property_test_suite(

                    property_test_code,

                    build_property_context(prompt_entry, model_result, formal_spec),

                    python_executable=test_python,

                    timeout_seconds=test_timeout_seconds,

                )

                _write_json(

                    property_result_path,

                    {

                        "id": test_id,

                        "input_fingerprint": property_result_fingerprint,

                        "report": property_report,

                    },

                )

            property_tests_passed = bool(property_report.get("passed"))

            if property_tests_passed:

                property_test_count += 1

            else:

                property_test_failures.append(

                    {

                        "id": test_id,

                        "report": property_report,

                    }

                )



            repaired_applied = False
            evaluation_model_result = model_result
            active_repair_rounds = repair_rounds if repair_rounds is not None else config.refinement_max_rounds

            if enable_repair:
                repair_path = task_dir / "repaired_response.json"
                cat_path = task_dir / "category_classification.json"
                cached_repair = None
                repair_fingerprint = _fingerprint({
                    "property_result_fingerprint": property_result_fingerprint,
                    "repair_model": repair_model or property_test_model,
                    "repair_rounds": active_repair_rounds,
                    "repair_version": "v5_monotonic_react_negation_memory",
                })
                if resume:
                    try:
                        cached_repair = _read_cached_artifact(repair_path, test_id, repair_fingerprint)
                    except Exception:
                        cached_repair = None

                if cached_repair is not None and isinstance(cached_repair.get("repaired_result"), list):
                    repaired_trajectory = cached_repair["repaired_result"]
                    repaired_applied = True
                else:
                    save_run_state(category=category, task_id=test_id, stage="trajectory_repair")
                    category_agent = BFCLCategoryAgent(
                        client=llm_client,
                        model=repair_model or property_test_model,
                    )
                    repair_agent = BFCLRepairAgent(
                        client=llm_client,
                        model=repair_model or property_test_model,
                    )
                    sem_memory = (
                        SemanticPatternMemory(output_dir / ".refinement_patterns.json")
                        if config.enable_semantic_memory
                        else None
                    )
                    adapter = BFCLTrajectoryRefinementAdapter(
                        prompt_entry=prompt_entry,
                        formal_spec=formal_spec,
                        property_test_code=property_test_code,
                        test_python=test_python,
                        test_timeout_seconds=test_timeout_seconds,
                        category_agent=category_agent,
                        repair_agent=repair_agent,
                        rerollout_fn=build_bfcl_rerollout_fn(handler, prompt_entry),
                    )
                    engine = MonotonicRefinementEngine(
                        max_rounds=max(1, active_repair_rounds),
                        temperature_schedule=AdaptiveTemperatureSchedule(
                            best_of_n_on_stagnation=config.refinement_best_of_n,
                        ),
                        semantic_memory=sem_memory,
                        enable_negation_probing=config.enable_negation_probing,
                    )
                    ref_res = engine.run(model_result.get("result", []), adapter)
                    cat_classification = adapter.last_category_classification
                    if cat_classification is not None:
                        _write_json(
                            cat_path,
                            {
                                "id": test_id,
                                "classified_category": cat_classification.category,
                                "confidence": cat_classification.confidence,
                                "reasoning": cat_classification.reasoning,
                                "category_guidelines": cat_classification.category_guidelines,
                            },
                        )
                    repaired_trajectory = ref_res.final_candidate
                    repaired_applied = bool(ref_res.improved or (adapter.last_repair_response and adapter.last_repair_response.success))
                    if ref_res.final_snapshot.is_clean:
                        property_tests_passed = True
                    if repaired_applied:
                        last_rep = adapter.last_repair_response
                        _write_json(
                            repair_path,
                            {
                                "id": test_id,
                                "input_fingerprint": repair_fingerprint,
                                "repaired_result": repaired_trajectory,
                                "category_classification": (
                                    {
                                        "category": cat_classification.category,
                                        "confidence": cat_classification.confidence,
                                        "reasoning": cat_classification.reasoning,
                                    }
                                    if cat_classification is not None
                                    else {}
                                ),
                                "feedback_applied": getattr(last_rep, "feedback_applied", ""),
                                "patches_applied": getattr(last_rep, "patches", []),
                                "analysis": getattr(last_rep, "analysis", []),
                                "refinement_trace": ref_res.to_dict(),
                            },
                        )
                    else:
                        repaired_trajectory = model_result.get("result", [])

                if repaired_applied:
                    evaluation_model_result = {
                        "id": test_id,
                        "result": repaired_trajectory,
                    }

            save_run_state(category=category, task_id=test_id, stage="official_bfcl_evaluation")

            valid, failure = _official_multi_turn_entry_valid(

                handler,

                evaluation_model_result,

                prompt_entry,

                possible_answer,

                EVALUATOR_MODEL_IDENTIFIER,

                category,

            )

            if valid:

                correct_count += 1

            elif failure is not None:

                failures.append(failure)

            pipeline_passed = valid and formal_spec_valid and property_tests_passed

            if pipeline_passed:

                pipeline_passed_count += 1

            task_results.append(

                {

                    "id": test_id,

                    "bfcl_passed": valid,

                    "formal_spec_status": formal_spec_status,

                    "formal_spec_passed": formal_spec_valid,

                    "property_tests_passed": property_tests_passed,

                    "repaired": repaired_applied,

                    "property_test_results": str(property_result_path.relative_to(output_dir)),

                    "pipeline_passed": pipeline_passed,

                }

            )

            task_duration = generation_durations.get(test_id, 0.0) + max(

                0.0, time.monotonic() - task_started

            )

            progress.finish_task(

                reused=(

                    response_reused.get(test_id, False)

                    and cached_spec is not None

                    and cached_property is not None

                    and cached_property_result is not None

                ),

                duration_seconds=task_duration,

            )

            save_run_state(

                category=category,

                task_id=test_id,

                stage="task_complete",

                tasks_completed=progress.completed,

            )

        total = len(official_model_results)

        accuracy = correct_count / total if total else 0.0

        _write_json(

            category_dir / "run_summary.json",

            {

                "dataset": "BFCL",

                "category": category,

                "model": model,

                "formal_spec_model": formal_spec_model,

                "property_test_model": property_test_model,

                "total": total,

                "passed": correct_count,

                "accuracy": accuracy,

                "formal_specs_passed": formal_spec_count,

                "formal_spec_failures": formal_spec_failures,

                "property_tests_passed": property_test_count,

                "property_test_failures": property_test_failures,

                "pipeline_passed": pipeline_passed_count,

                "official_evaluator": (

                    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker"

                ),

                "evaluator_model_identifier": EVALUATOR_MODEL_IDENTIFIER,

                "gold_loaded_after_generation": True,

                "failures": failures,

                "results": [

                    {

                        **task_result,

                        "response_file": response_files[task_result["id"]],

                    }

                    for task_result in task_results

                ],

            },

        )

        progress.finish_category(

            result=(

                f"BFCL {correct_count}/{total}; specs {formal_spec_count}/{total}; "

                f"pytest {property_test_count}/{total}; pipeline "

                f"{pipeline_passed_count}/{total}"

            )

        )

        save_run_state(

            category=category,

            task_id=None,

            stage="category_complete",

            tasks_completed=progress.completed,

        )

    save_run_state(

        status="completed",

        category=None,

        task_id=None,

        stage="complete",

        tasks_completed=progress.completed,

    )





def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--categories", nargs="+", choices=SUPPORTED_CATEGORIES, required=True)

    parser.add_argument("--model", required=True)

    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--formal-spec-model")

    parser.add_argument("--property-test-model")

    parser.add_argument("--test-python", default=sys.executable)

    parser.add_argument("--test-timeout-seconds", type=int, default=30)

    parser.add_argument("--enable-repair", action="store_true", help="Enable monotonic Thought -> Action -> Result repair from property test feedback")

    parser.add_argument("--repair-model", default=None, help="LLM model used for trajectory repair")

    parser.add_argument("--repair-rounds", type=int, default=None, help="Maximum monotonic repair rounds")

    args = parser.parse_args()

    try:

        run(

            categories=args.categories,

            limit=args.limit,

            model=args.model,

            output_dir=args.output_dir,

            resume=args.resume,

            formal_spec_model=args.formal_spec_model or args.model,

            property_test_model=args.property_test_model or args.model,

            test_python=args.test_python,

            test_timeout_seconds=args.test_timeout_seconds,

            enable_repair=args.enable_repair,

            repair_model=args.repair_model,

            repair_rounds=args.repair_rounds,

        )

    except (LLMClientError, APIError) as exc:

        status_path = args.output_dir / "bfcl_run_status.json"

        if status_path.is_file():

            try:

                run_state = json.loads(status_path.read_text(encoding="utf-8"))

            except (OSError, json.JSONDecodeError):

                run_state = {}

        else:

            run_state = {}

        run_state.update(

            {

                "status": "paused",

                "error_type": type(exc).__name__,

                "error": str(exc)[:2000],

            }

        )

        _write_json(status_path, run_state)

        location = ""

        if run_state.get("category") and run_state.get("task_id"):

            location = (

                f" at {run_state['category']} task {run_state['task_id']} "

                f"during {run_state.get('stage', 'unknown stage')}"

            )

        print(

            f"\n[PAUSED]{location}: provider/API request failed. "

            f"{type(exc).__name__}: {str(exc)[:300]}. Saved progress is in "

            f"{status_path}. Resolve the rate limit, then rerun with --resume.",

            flush=True,

        )

        raise SystemExit(75) from None





if __name__ == "__main__":

    main()

