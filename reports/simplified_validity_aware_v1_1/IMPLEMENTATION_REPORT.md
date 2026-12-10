# Simplified Ideal-AL V1.1 — CurrentMirror validity feedback

## 1. Audited path and scope

`simplified/orchestrator.py` appends every returned-invalid measured record to
`records` and persists history before proceeding (`records.append`, `_history`,
`append_jsonl_record`, around lines 243–249). The next iteration passes that
history to `propose_inverse_design_seed` (around line 192).

`inverse_design/context_selector.py::_usable_metric_values` requires literal
parameter_valid=True and simulation_valid=True plus finite target metrics.
Both `select_inverse_design_context` and `select_best_known_anchor` use this
eligibility. CurrentMirror follows `inverse_designer.py` → generic input
builder → generic prompt plus `current_mirror_v1.txt`. Failed points were
retained in storage but absent from positive prompt evidence.

The stated 0469 baseline of 25/25 simulation-invalid AL points comes from the
task background, not a fresh audit of inaccessible Ubuntu production data.
No production histories or physical experiments were read/written here.

## 2. Changes

Three production files only:

- `ActiveLearning/inverse_design/context_selector.py`: add
  `select_recent_simulation_failures`; existing positive function ASTs unchanged.
- `ActiveLearning/inverse_design/inverse_designer.py`: only CurrentMirror may
  attach nonempty negative context after the unchanged generic input builder.
- `ActiveLearning/inverse_design/prompt_builder.py`: append a short instruction
  and compact JSON only for CurrentMirror with a nonempty failure_context.

Added `ActiveLearning/tests/test_current_mirror_failure_context.py` (9 tests),
this report, synthetic prompt/payload examples, and a consolidated offline
runner/evidence under this report directory. The implementation phase left these files uncommitted; release freeze stages only the three production files, focused test and two approved provenance files.

`input_builder.py` was restored from this task's exact byte backup after an
existing genericity test identified that a family branch did not belong there.
The final implementation leaves it, all prompt templates, and all test
expectations unchanged. An early intermediate test failure is retained in the
earlier output logs; only `verified_offline_validation/` describes final code.

## 3. Selection contract

All three predicates are required:

```text
source == "active_learning_query"
status.parameter_valid is True
status.simulation_valid is False
```

Read append-ordered history backwards, stop after five matches, then present
that newest subset in chronological append order. There is no timestamp
sorting, MMR, performance scoring or extra retrieval. The projection is only
`sample_id`, a deep copy of `params`, and `simulation_valid:false`. No metrics,
status dictionaries, diagnostics, functional checks, topology, or failure
explanations are added. K_failure is fixed at 5.

## 4. Exact prompt examples

These are synthetic BIAS examples, not real 0469 parameter vectors.

Round 1: the additional fragment is exactly the empty string. No failure key
or instruction is serialized. The payload and full rendered prompt compare
equal to the frozen V1 implementations. Full evidence: `round1_payload.json`
and `round1_prompt.txt`.

Round 2 addition, exactly:

```text
Recent simulation-invalid points are negative evidence. Prefer regions supported by valid measured samples and avoid proposing parameters very close to repeatedly failed points. Do not interpret failed points as performance measurements.
{"failure_context":[{"params":{"BIAS":0.1},"sample_id":"al_1","simulation_valid":false},{"params":{"BIAS":0.2},"sample_id":"al_2","simulation_valid":false},{"params":{"BIAS":0.3},"sample_id":"al_3","simulation_valid":false},{"params":{"BIAS":0.4},"sample_id":"al_4","simulation_valid":false},{"params":{"BIAS":0.5},"sample_id":"al_5","simulation_valid":false}]}
```

See `round2_added_fragment.txt`, `round2_payload.json`, `round2_prompt.txt`.
Actual runtime uses the original candidate parameter names/values verbatim.

## 5. Evidence separation and experimental controls

Positive selection, anchor ranking and context preparation are unchanged.
No invalid record can enter them through this extension. No new history store
is created. The existing prompt logging path naturally captures the rendered
negative evidence.

Only the CurrentMirror caller opts in. OpAmp/Comparator/Filter payloads and
prompts were compared byte-for-byte to frozen V1 with failed history present;
all matched. Other families are excluded by the exact type guard, including
when a stray failure field is manually passed to the shared renderer.

Integrity checks found only the three intended modifications among the 316
frozen source files. N=1,000,000 / M=5,000 / q=5 / lambda=.7 / bank seed=42 /
max_iterations=5 / stop=true / round-complete stopping are unchanged. D0,
targets, bank, evaluator, SPICE flow and provider/model policy were not changed.

## 6. Offline verification

Command:

```powershell
Set-Location -LiteralPath 'D:\analogCkt\AG_simulation'
& 'C:\Users\clair\anaconda3\python.exe' -B `
  'reports/simplified_validity_aware_v1_1/run_offline_tests.py' `
  --output-dir 'reports/simplified_validity_aware_v1_1/verified_offline_validation'
```

Final full collection: **200 tests, 199 PASS, 1 FAIL, 0 ERROR, 0 SKIP**.
All 9 new tests passed, including the public inverse path with an injected
mock client, strict boolean/source filtering, newest-five selection,
non-mutation, V1 Round-1 equality, positive evidence separation and non-CM
prompt equality. M2/M3/MMR and the previously required release/legacy mocks
remain covered.

Known baseline failure:
`tests.test_inverse_designer.InverseDesignerTests.test_configured_client_uses_mocked_responses_api`.
It expects mocked client timeout=30.0; the existing implementation supplies
120.0. Running the same test against `llm_client.py` loaded from the immutable
V1 tag reproduced the identical failure. That source file is byte-unchanged.
Evidence: `known_baseline_failure.json`. No timeout, provider behavior or old
test expectation was changed to obtain a pass.

The new frozen-source oracle isolates its Git child from malformed
GIT_CONFIG_* variables left by legacy tests. This changes neither permanent
environment nor runtime provider configuration.

## 7. Diff and provenance

Task-scoped tracked diff:

```text
ActiveLearning/inverse_design/context_selector.py | 18 ++++++++++++++++++
ActiveLearning/inverse_design/inverse_designer.py |  7 ++++++-
ActiveLearning/inverse_design/prompt_builder.py   | 19 +++++++++++++++++--
3 files changed, 41 insertions(+), 3 deletions(-)
```

The new untracked test/report files are not included in git diff --stat.
`git_diff_stat.txt` preserves the full working-tree stat including the four
pre-existing unrelated dirty files; those were not touched. See also
`task_scoped_diff_stat.txt` and `integrity_checks.json`.

Development branch: `codex/simplified-validity-aware-v1.1`.
Implementation base commit: `6d03cb53b1e8f90e2b2ab5641320847f3210fae7`.
The controlled release is identified separately by annotated tag `simplified-validity-aware-v1.1`.
Frozen V1 annotated tag object remains
`4fff7488060258aca9e082d618cdf8d6bee01cd2`.
The implementation phase created no commit/release/tag. The subsequent controlled release freeze may commit only its explicit six-file whitelist. Neither phase executes SPICE, external LLM, D0 or AL.

## 8. Controlled comparison readiness

Implementation is ready for preparing the controlled 0469 V1 versus V1.1
comparison, with one explicitly reproduced pre-existing test failure and no
identified new regression. This is not a physical success claim. Later
execution must use separate run/output identity and a freshly reviewed V1.1
source identity/receipt while reusing the same reviewed D0, targets, bank,
physical fixture, LLM policy and five-iteration budget. Frozen V1 source
receipts must not be relabeled to admit modified V1.1 bytes.

SIMPLIFIED_VALIDITY_AWARE_V1_1_READY
