"""Run BFCL multi-turn generation, formal spec, property tests, and v5 monotonic refinement on SUBSET_12."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.bfcl_category_agent import BFCLCategoryAgent
from agents.bfcl_property_test_agent import BFCLPropertyTestAgent
from agents.bfcl_repair_agent import BFCLRepairAgent
from agents.refinement_adapters import BFCLTrajectoryRefinementAdapter
from agents.refinement_engine import MonotonicRefinementEngine
from agents.refinement_memory import AdaptiveTemperatureSchedule, SemanticPatternMemory
from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry
from bfcl_pipeline_runner import (
    EVALUATOR_MODEL_IDENTIFIER,
    _ProgressOpenAIHandler,
    _fingerprint,
    _formal_spec_problem,
    _official_multi_turn_entry_valid,
    _write_json,
    _write_text,
    build_bfcl_rerollout_fn,
)
from config import AppConfig
from formal_spec.adapter import FormalSpecAdapter
from llm.client import build_llm_client
from utils.bfcl_property_tests import (
    build_property_context,
    run_property_test_suite,
    validate_property_test_source,
)

SUBSET_12 = [
    "multi_turn_base_3",
    "multi_turn_base_1",
    "multi_turn_base_10",
    "multi_turn_miss_func_3",
    "multi_turn_miss_func_0",
    "multi_turn_miss_func_1",
    "multi_turn_miss_param_1",
    "multi_turn_miss_param_11",
    "multi_turn_miss_param_3",
    "multi_turn_long_context_3",
    "multi_turn_long_context_17",
    "multi_turn_long_context_4",
]


class _PacedLLMClient:
    def __init__(self, client: Any, min_interval: float = 1.5) -> None:
        self._client = client
        self._min_interval = min_interval
        self._last = 0.0

    def wait_slot(self) -> None:
        elapsed = time.monotonic() - self._last
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last = time.monotonic()

    def chat(self, **kwargs: Any) -> str:
        self.wait_slot()
        return self._client.chat(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SUBSET_12 BFCL refinement comparison.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs_bfcl_subset12_fresh")
    parser.add_argument("--repair-rounds", type=int, default=2)
    parser.add_argument("--max-steps-per-turn", type=int, default=20)
    parser.add_argument("--fresh", action="store_true", help="Clear output-dir before running")
    parser.add_argument("--reuse-responses", action="store_true", help="Reuse existing response.json files even if gen-model changed")
    parser.add_argument("--min-interval", type=float, default=3.0, help="Seconds between non-FC LLM calls")
    parser.add_argument("--gen-model", default=None)
    parser.add_argument("--spec-model", default=None)
    parser.add_argument("--prop-model", default=None)
    parser.add_argument("--repair-model", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import bfcl_eval.model_handler.base_handler as _bfcl_base_handler
    _bfcl_base_handler.MAXIMUM_STEP_LIMIT = max(1, args.max_steps_per_turn)

    config = AppConfig()
    # Ensure OpenAICompletionsHandler inside bfcl_eval sees the configured Groq/OpenAI key & URL
    os.environ["OPENAI_API_KEY"] = config.kilo_api_key
    if config.kilo_base_url:
        os.environ["OPENAI_BASE_URL"] = config.kilo_base_url

    model = args.gen_model or os.getenv("SUBSET12_GEN_MODEL") or config.resolve_model("code_generation")
    formal_spec_model = args.spec_model or os.getenv("SUBSET12_SPEC_MODEL") or config.resolve_model("formal_spec")
    property_test_model = args.prop_model or os.getenv("SUBSET12_PROP_MODEL") or config.resolve_model("property_test")
    repair_model = args.repair_model or os.getenv("SUBSET12_REPAIR_MODEL") or config.resolve_model("property_test")
    test_python = str(ROOT / ".venv" / "bin" / "python")
    output_dir = args.output_dir.resolve()
    if args.fresh and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Config: provider={config.provider} | gen={model} | spec={formal_spec_model} | "
        f"prop={property_test_model} | repair={repair_model} | repair_rounds={args.repair_rounds} | "
        f"max_steps_per_turn={args.max_steps_per_turn}",
        flush=True,
    )

    llm_client = _PacedLLMClient(build_llm_client(config), min_interval=args.min_interval)
    handler = _ProgressOpenAIHandler(
        model_name=model,
        temperature=0,
        registry_name=model,
        is_fc_model=True,
        request_timeout=config.request_timeout_seconds,
        gemini_compatible=("generativelanguage.googleapis.com" in config.kilo_base_url.lower()),
        on_request=llm_client.wait_slot,
    )

    cats = sorted({tid.rsplit("_", 1)[0] for tid in SUBSET_12})
    prompts_by_cat = {
        cat: {
            p["id"]: p
            for p in load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
        }
        for cat in cats
    }

    # Phase 1 + 2a + 2b (Answer-blind: no ground truth loaded yet!)
    records: list[dict[str, Any]] = []
    sem_memory = SemanticPatternMemory(output_dir / ".refinement_patterns.json")

    for idx, tid in enumerate(SUBSET_12, 1):
        cat = tid.rsplit("_", 1)[0]
        prompt_entry = prompts_by_cat[cat][tid]
        tid_hash = hashlib.sha256(tid.encode("utf-8")).hexdigest()
        task_dir = output_dir / cat / tid_hash
        resp_path = task_dir / "response.json"

        print(f"[{idx}/12] {tid}: starting...", flush=True)

        # 1. Response generation (reuse cached in output_dir if available & fingerprint matches)
        resp_fp = _fingerprint({"category": cat, "model": model, "prompt": prompt_entry})
        model_result = None
        if resp_path.is_file():
            try:
                cached = json.loads(resp_path.read_text(encoding="utf-8"))
                if (
                    cached.get("id") == tid
                    and isinstance(cached.get("result"), list)
                    and (args.reuse_responses or cached.get("input_fingerprint") == resp_fp)
                ):
                    model_result = cached
            except Exception:
                pass

        if model_result is None:
            raw_res, meta = handler.inference(
                deepcopy(prompt_entry),
                include_input_log=False,
                exclude_state_log=True,
            )
            model_result = {
                "id": tid,
                "result": raw_res,
                "inference_log": meta.get("inference_log", ""),
                "input_fingerprint": resp_fp,
            }
            _write_json(resp_path, model_result)
            print(f"  -> response generated ({len(raw_res)} turns)", flush=True)
        else:
            print(f"  -> response reused ({len(model_result['result'])} turns)", flush=True)

        # 2. Formal spec
        formal_problem = _formal_spec_problem(prompt_entry)
        spec_path = task_dir / "formal_spec.json"
        if spec_path.is_file():
            formal_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        else:
            formal_res = FormalSpecAdapter(client=llm_client, config=config).generate(
                formal_problem, model=formal_spec_model
            )
            formal_spec = formal_res.formal_spec
            _write_json(spec_path, formal_spec)

        # 3. Property test generation (validate syntax & >= 2 tests; retry once if truncated)
        prop_path = task_dir / "property_tests.py"
        prop_code = ""
        if prop_path.is_file() and prop_path.read_text(encoding="utf-8").strip():
            candidate_code = prop_path.read_text(encoding="utf-8")
            if not validate_property_test_source(candidate_code):
                prop_code = candidate_code

        if not prop_code:
            for gen_attempt in range(2):
                gen_tests = BFCLPropertyTestAgent(client=llm_client, model=property_test_model).generate(
                    task_text=formal_problem.text, formal_spec=formal_spec
                )
                prop_code = gen_tests.code
                if not validate_property_test_source(prop_code):
                    break
            _write_text(prop_path, prop_code)

        # 4. Property test execution BEFORE refinement
        before_report_path = task_dir / "property_before.json"
        if before_report_path.is_file():
            before_report = json.loads(before_report_path.read_text(encoding="utf-8"))
        else:
            before_report = run_property_test_suite(
                prop_code,
                build_property_context(prompt_entry, model_result, formal_spec),
                python_executable=test_python,
                timeout_seconds=30,
            )
            _write_json(before_report_path, before_report)

        prop_passed_before = int(before_report.get("tests_passed", 0))
        prop_failed_before = int(before_report.get("tests_failed", 0))
        prop_total_before = prop_passed_before + prop_failed_before
        all_prop_ok_before = bool(before_report.get("passed"))

        # 5. Monotonic v5 Refinement (Thought -> Action -> Result + Negation + Memory + Adaptive Temp)
        repair_path = task_dir / "repaired_response.json"
        repaired_trajectory = model_result["result"]
        prop_passed_after = prop_passed_before
        prop_total_after = prop_total_before
        improved = False
        rounds_executed = 0

        if repair_path.is_file():
            saved_rep = json.loads(repair_path.read_text(encoding="utf-8"))
            repaired_trajectory = saved_rep.get("repaired_result", repaired_trajectory)
            trace = saved_rep.get("refinement_trace", {})
            prop_passed_after = len(trace.get("final_passed_tests", []))
            failed_after_list = trace.get("final_failed_tests", [])
            prop_total_after = (
                prop_passed_after + len(failed_after_list)
                if (prop_passed_after or failed_after_list)
                else prop_total_before
            )
            improved = bool(trace.get("improved", False))
            rounds_executed = int(trace.get("rounds_executed", 0))
        else:
            adapter = BFCLTrajectoryRefinementAdapter(
                prompt_entry=prompt_entry,
                formal_spec=formal_spec,
                property_test_code=prop_code,
                test_python=test_python,
                test_timeout_seconds=30,
                category_agent=BFCLCategoryAgent(client=llm_client, model=repair_model),
                repair_agent=BFCLRepairAgent(client=llm_client, model=repair_model),
                rerollout_fn=build_bfcl_rerollout_fn(handler, prompt_entry),
            )
            engine = MonotonicRefinementEngine(
                max_rounds=max(1, args.repair_rounds),
                temperature_schedule=AdaptiveTemperatureSchedule(best_of_n_on_stagnation=2),
                semantic_memory=sem_memory,
                enable_negation_probing=True,
            )
            ref_res = engine.run(model_result["result"], adapter)
            repaired_trajectory = ref_res.final_candidate
            prop_passed_after = len(ref_res.final_snapshot.passed_tests)
            prop_total_after = (
                prop_passed_after + len(ref_res.final_snapshot.failed_tests)
                if (ref_res.final_snapshot.passed_tests or ref_res.final_snapshot.failed_tests)
                else prop_total_before
            )
            improved = ref_res.improved
            rounds_executed = ref_res.rounds_executed
            if rounds_executed > 0 or improved:
                _write_json(
                    repair_path,
                    {
                        "id": tid,
                        "repaired_result": repaired_trajectory,
                        "refinement_trace": ref_res.to_dict(),
                    },
                )

        print(
            f"  -> prop before: {prop_passed_before}/{prop_total_before} | "
            f"prop after: {prop_passed_after}/{prop_total_after} (rounds={rounds_executed}, improved={improved})",
            flush=True,
        )
        records.append({
            "id": tid,
            "category": cat,
            "raw_result": model_result["result"],
            "repaired_result": repaired_trajectory,
            "prop_passed_before": prop_passed_before,
            "prop_total_before": prop_total_before,
            "prop_passed_after": prop_passed_after,
            "prop_total_after": prop_total_after,
            "rounds": rounds_executed,
            "improved": improved,
        })

    # Phase 3: Official BFCL Ground-Truth Evaluation AFTER all generation & repair finishes
    answers_by_cat = {
        cat: {a["id"]: a for a in load_ground_truth_entry(cat)}
        for cat in cats
    }

    summary_rows = []
    for rec in records:
        tid = rec["id"]
        cat = rec["category"]
        prompt_entry = prompts_by_cat[cat][tid]
        possible_answer = answers_by_cat[cat][tid]

        bfcl_ok_before, bfcl_err_before = _official_multi_turn_entry_valid(
            handler, {"id": tid, "result": rec["raw_result"]}, prompt_entry, possible_answer, f"{EVALUATOR_MODEL_IDENTIFIER}_before", cat
        )
        bfcl_ok_after, bfcl_err_after = _official_multi_turn_entry_valid(
            handler, {"id": tid, "result": rec["repaired_result"]}, prompt_entry, possible_answer, f"{EVALUATOR_MODEL_IDENTIFIER}_after", cat
        )
        summary_rows.append({
            "id": tid,
            "prop_passed_before": rec["prop_passed_before"],
            "prop_total_before": rec["prop_total_before"],
            "bfcl_before": bfcl_ok_before,
            "bfcl_err_before": bfcl_err_before,
            "prop_passed_after": rec["prop_passed_after"],
            "prop_total_after": rec["prop_total_after"],
            "bfcl_after": bfcl_ok_after,
            "bfcl_err_after": bfcl_err_after,
            "rounds": rec["rounds"],
            "improved": rec["improved"],
        })

    _write_json(output_dir / "subset12_summary.json", summary_rows)

    print("\n=== SUBSET_12 RESULTS ===", flush=True)
    for r in summary_rows:
        print(
            f"{r['id']:<28} | PropBefore: {r['prop_passed_before']}/{r['prop_total_before']} | "
            f"BFCLBefore: {'PASS' if r['bfcl_before'] else 'FAIL'} | "
            f"PropAfter: {r['prop_passed_after']}/{r['prop_total_after']} | "
            f"BFCLAfter: {'PASS' if r['bfcl_after'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()

