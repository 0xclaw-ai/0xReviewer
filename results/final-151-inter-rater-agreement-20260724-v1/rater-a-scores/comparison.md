# Final-151 single-human provisional results

> Not formal gold: one human rater, no kappa, no adjudication.

## Primary accuracy cohort (101 projects)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.772 | 0.218 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.327 | 0.172 | 0.782 | 0.050 | 0.500 | 0.091 | 0.392 |
| deepseek_readonly_agent | 0.347 | 0.324 | 0.990 | 0.048 | 0.750 | 0.090 | 0.619 |
| agent_as_a_judge_full_repository | 0.376 | 0.278 | 0.822 | 0.070 | 0.750 | 0.128 | 0.412 |
| codevisionary_full_repository | 0.386 | 0.174 | 0.495 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.178 | 0.156 | 0.426 | 0.062 | 0.250 | 0.100 | 0.155 |
| pure_eg_router | 0.178 | 0.112 | 0.248 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.545 | 0.350 | 0.911 | 0.143 | 0.250 | 0.182 | 0.062 |

## All 151 projects (secondary descriptive aggregation)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.762 | 0.216 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.358 | 0.203 | 0.768 | 0.036 | 0.500 | 0.067 | 0.367 |
| deepseek_readonly_agent | 0.384 | 0.361 | 0.974 | 0.035 | 0.750 | 0.067 | 0.558 |
| agent_as_a_judge_full_repository | 0.404 | 0.340 | 0.821 | 0.048 | 0.750 | 0.090 | 0.408 |
| codevisionary_full_repository | 0.430 | 0.243 | 0.497 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.219 | 0.175 | 0.430 | 0.045 | 0.250 | 0.077 | 0.143 |
| pure_eg_router | 0.192 | 0.117 | 0.238 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.523 | 0.353 | 0.861 | 0.100 | 0.250 | 0.143 | 0.061 |

Formal blockers:

- only one real human annotator completed Final-151
- no independent second-human annotation or Cohen kappa
- no distinct-human adjudication ledger
- predictions were executed after the single-rater file was delivered
