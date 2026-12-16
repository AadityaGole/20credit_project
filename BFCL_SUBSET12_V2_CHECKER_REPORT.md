# BFCL `SUBSET_12` Latest Refinement Run (V3b) — Unit Checker Pass & Error Report

- **Output Directory**: `runs_bfcl_subset12_v2/`
- **Runner Command**: `.venv-bfcl/bin/python -u scratch/run_subset12.py --output-dir runs_bfcl_subset12_v2 --min-interval 4.5 --max-steps-per-turn 12`
- **Configuration**: `provider=gemini`, `gen=gemini-3.5-flash-lite`, `spec=gemini-3.5-flash-lite`, `prop=gemini-3.5-flash-lite`, `repair=gemini-3.5-flash-lite`, `repair_rounds=2`, `max_steps_per_turn=12`
- **Evaluator**: Official BFCL multi-turn unit checker (`bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker`) + trajectory turn-count validation

---

## 1. Aggregate Results Summary

| Metric | Before Refinement | After Refinement | Delta |
|---|---:|---:|---:|
| **Generated Property Tests Passed** | **33 / 43** (76.7%) | **37 / 43** (86.0%) | **+4 (+9.3%)** |
| **Official BFCL Unit Checker Passed** | **5 / 12** (41.7%) | **5 / 12** (41.7%) | **0** |
| **Regressions (`PASS -> FAIL`)** | — | **0 / 5** | Eliminated (down from 2 in V2 & V3a) |
| **Harmful Patches Blocked (`extra_penalty` Gate)** | — | **3 tasks** (`base_1`, `base_10`, `miss_param_3`) | Preserved valid state |

### Version Progression Across Refinement Iterations (`SUBSET_12`)

| Version | Key Method / Prompt Updates | Prop (Before $\rightarrow$ After) | BFCL (Before $\rightarrow$ After) | `PASS -> FAIL` Regressions |
|---|---|---:|---:|---:|
| **V1** *(Monotonic v5 Baseline)* | ReAct repair prompt, negation prober, episodic & semantic memory | 32/39 $\rightarrow$ 35/39 | 7/12 $\rightarrow$ 6/12 | 1 (`long_context_17`) |
| **V2** *(Cross-Prompt Overhaul)* | Banned spec-only meta-tests & partial allow-lists; parameter-role rules; calibrated `SPEC_ERROR` | 32/43 $\rightarrow$ 37/43 | 6/12 $\rightarrow$ 4/12 | 2 (`miss_func_3`, `long_context_17`) |
| **V3a** *(`runs_bfcl_subset12_fresh/`)* | `EXPECTED_TURN_COUNT` holdout slots, `turn_emptied_by_patch`, `extra_penalty` gate, lazy mock execution | 36/45 $\rightarrow$ 38/45 | 6/12 $\rightarrow$ 4/12 | 2 (`miss_func_0`, `long_context_17`) |
| **V3b** *(`runs_bfcl_subset12_v2/`, latest)* | `RUNTIME_AVAILABLE_TOOLS`, `unlocked_runtime_tool_deleted`, `identifier_corrupted_by_patch`, unconditional adapter check, prefix/identifier prompt guards | **33/43 $\rightarrow$ 37/43** | **5/12 $\rightarrow$ 5/12** | **0** |

---

## 2. Per-Task Summary Table

| # | Task ID | Prop Before | Prop After | Rounds | Improved | BFCL Before | BFCL After | Refinement Outcome Summary |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `multi_turn_base_3` | 3/3 | 3/3 | 0 | `False` | **PASS** | **PASS** | Clean initial snapshot (`rounds=0`, 0 LLM repair calls) |
| 2 | `multi_turn_base_1` | 3/3 | 3/3 | 2 | `False` | **PASS** | **PASS** | R1 multi-patch rejected (`extra_penalty 1 -> 3`); R2 abstained (`NO_OP`) |
| 3 | `multi_turn_base_10` | 0/2 | 0/2 | 2 | `False` | **FAIL** | **FAIL** | R1 rejected (`extra_penalty 7 -> 10`); R2 abstained (`NO_OP`); episode stopped at 2/5 turns |
| 4 | `multi_turn_miss_func_3` | 2/4 | 2/4 | 1 | `False` | **FAIL** | **FAIL** | Abstained (`NO_OP`); episode stopped at 1/3 turns |
| 5 | `multi_turn_miss_func_0` | 2/3 | 3/3 | 2 | `True` | **FAIL** | **FAIL** | R1 accepted (`modify` `grep`); unlocked `sort` preserved; filesystem state still differed (`extra:document/previous_report.pdf`) |
| 6 | `multi_turn_miss_func_1` | 2/3 | 3/3 | 2 | `True` | **FAIL** | **FAIL** | R1 accepted (`modify` `grep`); Turn-1 `cp`+`rm` workaround left Turn-2 `mv` response missing |
| 7 | `multi_turn_miss_param_1` | 3/4 | 4/4 | 2 | `True` | **PASS** | **PASS** | R1 accepted (`modify` `tail`); preserved BFCL pass |
| 8 | `multi_turn_miss_param_11` | 3/4 | 4/4 | 2 | `True` | **FAIL** | **FAIL** | R1 accepted (`modify` `post_tweet`); R2 rejected (`no monotonic improvement`); extra `temp` dir remained in `GorillaFileSystem` |
| 9 | `multi_turn_miss_param_3` | 1/3 | 1/3 | 2 | `False` | **FAIL** | **FAIL** | R1 rejected (`extra_penalty 2 -> 5`); R2 abstained (`NO_OP`); extra `safe_folder` directories remained |
| 10 | `multi_turn_long_context_3` | 5/5 | 5/5 | 0 | `False` | **PASS** | **PASS** | Clean initial snapshot (`rounds=0`, 0 LLM repair calls) |
| 11 | `multi_turn_long_context_17` | 4/4 | 4/4 | 2 | `False` | **PASS** | **PASS** | Protected clean `"Kelly"` identifier (previously regressed in V1/V2/V3a) |
| 12 | `multi_turn_long_context_4` | 5/5 | 5/5 | 2 | `False` | **FAIL** | **FAIL** | R1 empty action list; R2 abstained (`NO_OP`); `report.txt` content mismatch |

---

## 3. Exact BFCL Unit Checker Pass & Error Messages (Task-by-Task)

All messages below are extracted directly from `runs_bfcl_subset12_v2/subset12_summary.json`.

### Passing Tasks (5 / 12 — Both Before & After)

1. **`multi_turn_base_3`**
   - **BFCL Before**: `PASS` (`valid: True`, `bfcl_err_before: null`)
   - **BFCL After**: `PASS` (`valid: True`, `bfcl_err_after: null`)
   - **Note**: Checker verified final mock instance state and execution responses matched ground truth (`2` turns).

2. **`multi_turn_base_1`**
   - **BFCL Before**: `PASS` (`valid: True`, `bfcl_err_before: null`)
   - **BFCL After**: `PASS` (`valid: True`, `bfcl_err_after: null`)
   - **Note**: Checker verified final mock instance state and execution responses matched ground truth (`4` turns). Round 1 tried 9 patches (`extra_penalty 1 -> 3`) which were rolled back by the non-regression gate.

3. **`multi_turn_miss_param_1`**
   - **BFCL Before**: `PASS` (`valid: True`, `bfcl_err_before: null`)
   - **BFCL After**: `PASS` (`valid: True`, `bfcl_err_after: null`)
   - **Note**: Round 1 applied a surgical `modify` on `tail` (`Prop: 3/4 -> 4/4`), and BFCL remained `PASS` across all `5` turns.

4. **`multi_turn_long_context_3`**
   - **BFCL Before**: `PASS` (`valid: True`, `bfcl_err_before: null`)
   - **BFCL After**: `PASS` (`valid: True`, `bfcl_err_after: null`)
   - **Note**: Checker verified final mock instance state and execution responses matched ground truth (`2` turns).

5. **`multi_turn_long_context_17`**
   - **BFCL Before**: `PASS` (`valid: True`, `bfcl_err_before: null`)
   - **BFCL After**: `PASS` (`valid: True`, `bfcl_err_after: null`)
   - **Note**: Passed across all `3` turns (`Prop: 4/4 -> 4/4`); unlike V1/V2/V3a, `add_contact(user_name="Kelly")` was not corrupted.

---

### Failing Tasks (7 / 12 — Detailed Error Messages)

6. **`multi_turn_base_10`** *(Turn-Count Mismatch)*
   - **BFCL Before**: `FAIL`
     - **Error**: `"BFCL model response turns do not match the expected trajectory length."`
     - **Counts**: `model_turn_count = 2`, `expected_turn_count = 5`
   - **BFCL After**: `FAIL` *(Identical)*
     - **Error**: `"BFCL model response turns do not match the expected trajectory length."`
     - **Counts**: `model_turn_count = 2`, `expected_turn_count = 5`

7. **`multi_turn_miss_func_3`** *(Turn-Count Mismatch)*
   - **BFCL Before**: `FAIL`
     - **Error**: `"BFCL model response turns do not match the expected trajectory length."`
     - **Counts**: `model_turn_count = 1`, `expected_turn_count = 3`
   - **BFCL After**: `FAIL` *(Identical)*
     - **Error**: `"BFCL model response turns do not match the expected trajectory length."`
     - **Counts**: `model_turn_count = 1`, `expected_turn_count = 3`

8. **`multi_turn_miss_func_0`** *(Mock Instance State Mismatch)*
   - **BFCL Before**: `FAIL`
     - **`error_type`**: `multi_turn:instance_state_mismatch`
     - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
     - **Observed Diff (`differences.root`)**: `extra: document/previous_report.pdf` present in model `GorillaFileSystem` state (`details_keys: ['differences', 'model_instance_state', 'ground_truth_instance_state']`).
   - **BFCL After**: `FAIL`
     - **`error_type`**: `multi_turn:instance_state_mismatch`
     - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
     - **Note**: Round 1 modified `grep` (`Prop: 2/3 -> 3/3`), changing `execution_result`, while the underlying `extra: document/previous_report.pdf` filesystem state difference remained unchanged.

9. **`multi_turn_miss_func_1`** *(Execution Response Mismatch)*
   - **BFCL Before**: `FAIL`
     - **`error_type`**: `multi_turn:execution_response_mismatch`
     - **`error_message`**: `"Model response execution results so far does not contain all the ground truth response execution results for turn 2."`
     - **`missing_items`**: `['{"result": "\'log.txt\' moved to \'archive/log.txt\'"}']`
   - **BFCL After**: `FAIL` *(Identical)*
     - **`error_type`**: `multi_turn:execution_response_mismatch`
     - **`error_message`**: `"Model response execution results so far does not contain all the ground truth response execution results for turn 2."`
     - **`missing_items`**: `['{"result": "\'log.txt\' moved to \'archive/log.txt\'"}']`

10. **`multi_turn_miss_param_11`** *(Mock Instance State Mismatch)*
    - **BFCL Before**: `FAIL`
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
      - **Observed Diff (`differences.root`)**: `extra: temp` directory in model `GorillaFileSystem` state.
    - **BFCL After**: `FAIL` *(Identical BFCL error)*
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
      - **Note**: Round 1 fixed `post_tweet` (`Prop: 3/4 -> 4/4`); Round 2 attempted modifying `cd` to `mkdir`, which was rejected (`no monotonic improvement over best checkpoint`), leaving the unrequested `temp` directory in `GorillaFileSystem`.

11. **`multi_turn_miss_param_3`** *(Mock Instance State Mismatch)*
    - **BFCL Before**: `FAIL`
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
      - **Observed Diff (`differences.root`)**: `extra: projects/photography/safe_folder`, `extra: safe_folder` in model `GorillaFileSystem` state.
    - **BFCL After**: `FAIL` *(Identical)*
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`

12. **`multi_turn_long_context_4`** *(Mock Instance State Mismatch)*
    - **BFCL Before**: `FAIL`
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`
      - **Observed Diff (`differences.root`)**: `changed: report.txt/content` in model `GorillaFileSystem` state.
    - **BFCL After**: `FAIL` *(Identical)*
      - **`error_type`**: `multi_turn:instance_state_mismatch`
      - **`error_message`**: `"Model instance for GorillaFileSystem does not match the state with ground truth instance."`

