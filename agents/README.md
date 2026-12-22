# Agents Architecture & Development Timeline

This directory contains all LLM-backed agents, deterministic executors, probing utilities, memory modules, and monotonic refinement controllers developed across the **Fault Detection Using Agentic AI** (**Extended AgentCoder 2.0**) project.

---

## 1. Chronological Timeline of Agent Development

The multi-agent system evolved across four distinct architectural phases as the project expanded from Python function synthesis (`MBPP`, `DS-1000`, `BigCodeBench`) and single-turn API calls (`API-Bank`) into stateful multi-turn tool trajectories (`BFCL`).

```text
Phase 1: Core Synthesis & Verification (MBPP / DS-1000 / API-Bank)
  common.py -> RequirementAnalyzer -> PreCodeTestPlanner -> ProgrammerAgent / APIBankCallAgent
            -> UnitTestAgent + PropertyTestAgent (Hypothesis) -> BenchmarkExecutor

Phase 2: BFCL Deterministic Property Critics (v1 -> v2 -> v3)
  BFCLPropertyTestAgent (pytest invariants over TRAJECTORY, CALLS, TOOL_SCHEMAS)

Phase 3: In-Place Surgical Repair & Two-Stage Category Diagnostics
  BFCLCategoryAgent (Prompt 1) -> BFCLRepairAgent (Prompt 2 + Error Codes + Surgical Patcher)

Phase 4: Monotonic Refinement Loop, Negation Probing & Memory (V1 -> V5.1)
  MonotonicRefinementEngine + NegationProber + RefinementMemory + BFCLTrajectoryRefinementAdapter
```

| Phase | Target Benchmarks | Key Architectural Shift | Agents Introduced / Upgraded |
|:---|:---|:---|:---|
| **Phase 1** | MBPP, DS-1000, BigCodeBench, API-Bank | Separated pre-code requirements & formal specs from implementation; added Hypothesis property testing alongside unit tests. | `common.py`, `requirement_analyzer.py`, `pre_code_test_planner.py`, `programmer_agent.py`, `api_bank_call_agent.py`, `unit_test_agent.py`, `property_test_agent.py`, `test_executor.py` |
| **Phase 2** | BFCL Multi-Turn (`v1 -> v3`) | Replaced randomized Hypothesis fuzzing with deterministic pytest invariant critics over saved multi-turn trajectories. | `bfcl_property_test_agent.py` |
| **Phase 3** | BFCL Multi-Turn (Surgical + 2-Stage) | Replaced turn-collapsing full rewrites with call indexing, in-place JSON patches, diagnostic error codes, and BFCL category classification. | `bfcl_repair_agent.py`, `bfcl_category_agent.py` |
| **Phase 4** | BFCL `SUBSET_12` (`V1 -> V5.1`) | Added `Thought -> Action -> Result` monotonic rollback (`(#pass, -fail, -penalty)`), parameter negation probes, episodic/semantic memory, mock state diffs, and gated closed-loop re-rollouts. | `refinement_engine.py`, `negation_prober.py`, `refinement_memory.py`, `refinement_adapters.py` (+ `bfcl_repair_agent.py` upgrades) |

---

## 2. Detailed Agent Reference

### Phase 1: Code Synthesis, API-Bank & Testing Pipeline

1. **[`common.py`](./common.py)** *(Shared Infrastructure)*
   - **Purpose**: Lightweight shared helpers used by all prompt-driven agents.
   - **Key Functions**: `load_prompt()` (loads templates from `prompts/`), `extract_code_block()` (strips Markdown fences cleanly), and `normalize_whitespace()`.

2. **[`requirement_analyzer.py`](./requirement_analyzer.py)** *(Pre-Code Analysis)*
   - **Classes**: `RequirementAnalyzer`, `RequirementAnalysis`
   - **Prompt**: `prompts/requirement_analysis.txt`
   - **Role**: Converts raw task descriptions and formal spec context into concise, implementation-independent behavioral constraints and edge cases before any code is written.

3. **[`pre_code_test_planner.py`](./pre_code_test_planner.py)** *(Test Design)*
   - **Classes**: `PreCodeTestPlanner`, `PlannedTestCases`
   - **Prompt**: `prompts/test_case_plan_prompt.txt`
   - **Role**: Plans observable normal and boundary test cases from requirements prior to code generation, breaking confirmation bias between implementation and tests.

4. **[`programmer_agent.py`](./programmer_agent.py)** *(Implementation & Iterative Code Repair)*
   - **Classes**: `ProgrammerAgent`, `CodeGenerationResult`
   - **Prompt**: `prompts/programmer_prompt.txt`
   - **Role**: Generates self-contained Python functions from the task text, requirement summary, formal spec, and test plan; handles iterative repair when `BenchmarkExecutor` returns unit or property-test failures.

5. **[`api_bank_call_agent.py`](./api_bank_call_agent.py)** *(API-Bank Dialogue Tool Calling)*
   - **Classes**: `APIBankCallAgent`, `GeneratedAPICall`
   - **Role**: Specialized agent for API-Bank Level 1 and Level 2 turns, producing canonical wrapper calls in `[ApiName(param='value')]` syntax evaluated by `evaluation/api_bank_evaluator.py`.

6. **[`unit_test_agent.py`](./unit_test_agent.py)** *(Example-Based Unit Testing — Testing II)*
   - **Classes**: `UnitTestAgent`, `GeneratedUnitTests`
   - **Prompt**: `prompts/unit_test_prompt.txt`
   - **Role**: Synthesizes compact deterministic `assert`-based tests covering normal paths and edge cases (empty inputs, singletons, duplicates, or `evaluate_api_call()` for API-Bank).

7. **[`property_test_agent.py`](./property_test_agent.py)** *(Hypothesis PBT — Testing II)*
   - **Classes**: `PropertyTestAgent`, `GeneratedPropertyTests`
   - **Prompt**: `prompts/property_test_prompt.txt`
   - **Role**: Translates 3-stage formal specifications (`Precondition`, `Postcondition`, `invariants`) into bounded Hypothesis `@given` property tests to uncover minimal counterexamples.

8. **[`test_executor.py`](./test_executor.py)** *(Isolated Subprocess Execution — Testing III)*
   - **Classes**: `BenchmarkExecutor`, `ExecutionReport`, `ExecutionSection`
   - **Role**: Executes both unit and Hypothesis property suites in isolated subprocesses with timeout protection, parsing pass/fail counts, tracebacks, and runtime errors into structured reports.

---

### Phase 2: BFCL Deterministic Property Critics

9. **[`bfcl_property_test_agent.py`](./bfcl_property_test_agent.py)** *(Trajectory Property Critic)*
   - **Classes**: `BFCLPropertyTestAgent`, `GeneratedBFCLPropertyTests`
   - **Prompt**: `prompts/bfcl_property_test_prompt.txt` (iterated across **v1 $\rightarrow$ v2 $\rightarrow$ v3**)
   - **Role**: Generates deterministic pytest invariant suites (with Hypothesis disabled) that inspect `bfcl_property_context` (`TRAJECTORY`, `CALLS`, `TOOL_SCHEMAS`, `RUNTIME_AVAILABLE_TOOLS`, `TEXT_RESPONSES`, `EXPECTED_TURN_COUNT`, `FORMAL_SPEC`) without touching BFCL ground truth.

---

### Phase 3: BFCL Two-Stage Diagnostics & Surgical Repair

10. **[`bfcl_category_agent.py`](./bfcl_category_agent.py)** *(Stage-1 Category Triage — Prompt 1)*
    - **Classes**: `BFCLCategoryAgent`, `BFCLCategoryClassification`
    - **Prompt**: `prompts/bfcl_category_prompt.txt`
    - **Role**: Runs ahead of the repair prompt on failing BFCL tasks. Analyzes conversation turns, compact tool schemas, indexed tool calls, and `property_test_results.json` failures to classify the task into one of `multi_turn_base`, `multi_turn_miss_func`, `multi_turn_miss_param`, or `multi_turn_long_context` and generate category-tailored repair guidelines.

11. **[`bfcl_repair_agent.py`](./bfcl_repair_agent.py)** *(Stage-2 Conservative Surgical Repair — Prompt 2)*
    - **Classes**: `BFCLRepairAgent`, `RepairedBFCLTrajectory`
    - **Prompt**: `prompts/bfcl_repair_prompt.txt`
    - **Key Functions**:
      - `load_property_report_from_json()`: Reads per-task `property_test_results.json` directly from disk.
      - `_classify_property_error_code()`: Maps pytest failure tracebacks to structured error codes (`E_TOOL_NOT_IN_SCHEMA`, `E_MISSING_PARAM_OR_STEP`, `E_ARG_TYPE_MISMATCH`, `E_TRAJECTORY_SEQUENCE`, `E_TEST_LOOKUP_CRASH`, `E_TEST_SYNTAX`).
      - `format_property_feedback()`: Assembles rich failure blocks combining error codes, failing assertions, pytest source, negation-probe outputs, linked formal-spec operations, and structural/mock diagnostics.
      - `index_trajectory_calls()` & `apply_surgical_patches()`: Assigns sequential `call_id`s across turns and applies atomic `modify`, `delete`, or `insert_after` edits in-place while preserving 100% of turn counts and assistant text.
    - **Role**: Uses `Thought -> Action -> Result` reasoning to distinguish `REAL_BUG` vs. `SPEC_ERROR` vs. `UNCLEAR`, patching only confirmed bugs while protecting already-passing tests.

---

### Phase 4: Monotonic Refinement Loop, Probing & Memory (`V1–V5.1`)

12. **[`refinement_engine.py`](./refinement_engine.py)** *(Monotonic Refinement Controller)*
    - **Classes**: `MonotonicRefinementEngine`, `RefinementAdapter` (Protocol), `EvaluationSnapshot`, `FailureDetail`, `ProposedAction`, `RefinementResult`
    - **Helpers**: `match_formal_spec_context()`, `format_protected_passing_tests()`, `format_enriched_failures()`, `format_semantic_lessons()`
    - **Role**: Dataset-independent `Thought -> Action -> Result` loop that evaluates candidates using the lexicographic score `(#passed_tests, -failed_tests, -extra_penalty)`, generates best-of-$N$ candidate actions, verifies every change against all tests, and rolls back any candidate that regresses a previously passing test or increases `extra_penalty`.

13. **[`negation_prober.py`](./negation_prober.py)** *(Parameter-Negation Sensitivity Probing)*
    - **Classes**: `NegationProbeResult`, `NegatedProbeCase`
    - **Key Functions**: `negate_value()`, `extract_test_functions()`, `probe_python_property_negations()`, `probe_context_property_negations()`, `format_negation_probes_for_prompt()`
    - **Role**: Perturbs or negates failing parameter values (`int`, `float`, `bool`, `str`, `list`, `dict`) and re-runs the implicated pytest check in a temporary sandbox. If negating the argument leaves the test failing identically, it signals a brittle/vacuous property test (`SPEC_ERROR`) rather than an actual parameter bug.

14. **[`refinement_memory.py`](./refinement_memory.py)** *(Episodic/Semantic Memory & Temperature Scheduling)*
    - **Classes**: `RoundRecord`, `RefinementMemory`, `SemanticPatternMemory`, `AdaptiveTemperatureSchedule`
    - **Role**: Maintains short-term per-task round history (preventing repeated failed patches), persists cross-task semantic repair lessons retrieved by failure signature similarity, and escalates sampling diversity (`temperature` & `best_of_n`) when consecutive rounds stall.

15. **[`refinement_adapters.py`](./refinement_adapters.py)** *(BFCL Adapter for Monotonic Refinement)*
    - **Class**: `BFCLTrajectoryRefinementAdapter`
    - **Role**: Bridges `MonotonicRefinementEngine` with BFCL multi-turn evaluation by combining:
      - `resolve_runtime_tool_names()` (`RUNTIME_AVAILABLE_TOOLS` via `involved_classes`)
      - `validate_trajectory_structure()` (`structural_validator.py` guards: `turn_emptied_by_patch`, `unlocked_runtime_tool_deleted`, `identifier_corrupted_by_patch`, `tag_duplicated_into_content`)
      - `run_mock_execution_with_trace()` & `_diff_mock_instances()` / `analyze_state_diff_issues()` (simulates mock environment state transitions and captures execution traces/errors without touching ground truth)
      - `infer_fail_turn()` & `rerollout_fn` (targets the earliest failing turn for gated closed-loop trajectory re-rollout).
