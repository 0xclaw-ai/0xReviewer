# Final-151 single-human provisional results

> Not formal gold: one human rater, no kappa, no adjudication.

## Primary accuracy cohort (101 projects)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.495 | 0.166 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.238 | 0.156 | 0.782 | 0.025 | 0.333 | 0.047 | 0.398 |
| deepseek_readonly_agent | 0.238 | 0.303 | 0.990 | 0.032 | 0.667 | 0.061 | 0.622 |
| agent_as_a_judge_full_repository | 0.386 | 0.310 | 0.822 | 0.047 | 0.667 | 0.087 | 0.418 |
| codevisionary_full_repository | 0.366 | 0.229 | 0.495 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.178 | 0.164 | 0.426 | 0.062 | 0.333 | 0.105 | 0.153 |
| pure_eg_router | 0.129 | 0.097 | 0.248 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.644 | 0.440 | 0.911 | 0.143 | 0.333 | 0.200 | 0.061 |

## All 151 projects (secondary descriptive aggregation)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.517 | 0.170 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.278 | 0.197 | 0.768 | 0.036 | 0.500 | 0.067 | 0.367 |
| deepseek_readonly_agent | 0.285 | 0.368 | 0.974 | 0.035 | 0.750 | 0.067 | 0.558 |
| agent_as_a_judge_full_repository | 0.391 | 0.332 | 0.821 | 0.032 | 0.500 | 0.060 | 0.415 |
| codevisionary_full_repository | 0.404 | 0.261 | 0.497 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.199 | 0.171 | 0.430 | 0.045 | 0.250 | 0.077 | 0.143 |
| pure_eg_router | 0.152 | 0.113 | 0.238 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.596 | 0.429 | 0.861 | 0.100 | 0.250 | 0.143 | 0.061 |

Formal blockers:

- only one real human annotator completed Final-151
- no independent second-human annotation or Cohen kappa
- no distinct-human adjudication ledger
- predictions were executed after the single-rater file was delivered
