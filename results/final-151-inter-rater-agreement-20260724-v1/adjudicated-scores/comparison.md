# Final-151 distinct-human adjudicated results

> Two independent human annotations plus a distinct human adjudicator; predictions remained label-free.

## Primary accuracy cohort (101 projects)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.535 | 0.174 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.257 | 0.161 | 0.782 | 0.025 | 0.333 | 0.047 | 0.398 |
| deepseek_readonly_agent | 0.248 | 0.303 | 0.990 | 0.032 | 0.667 | 0.061 | 0.622 |
| agent_as_a_judge_full_repository | 0.396 | 0.310 | 0.822 | 0.047 | 0.667 | 0.087 | 0.418 |
| codevisionary_full_repository | 0.376 | 0.231 | 0.495 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.178 | 0.161 | 0.426 | 0.062 | 0.333 | 0.105 | 0.153 |
| pure_eg_router | 0.139 | 0.102 | 0.248 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.634 | 0.433 | 0.911 | 0.143 | 0.333 | 0.200 | 0.061 |

## All 151 projects (secondary descriptive aggregation)

| Method | Exact | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_sup | 0.563 | 0.180 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| deepseek_text_only | 0.298 | 0.201 | 0.768 | 0.036 | 0.500 | 0.067 | 0.367 |
| deepseek_readonly_agent | 0.305 | 0.372 | 0.974 | 0.035 | 0.750 | 0.067 | 0.558 |
| agent_as_a_judge_full_repository | 0.404 | 0.337 | 0.821 | 0.032 | 0.500 | 0.060 | 0.415 |
| codevisionary_full_repository | 0.411 | 0.262 | 0.497 | NA | 0.000 | 0.000 | 0.000 |
| cmu_paper_reviewer_cem_adapter | 0.199 | 0.167 | 0.430 | 0.045 | 0.250 | 0.077 | 0.143 |
| pure_eg_router | 0.159 | 0.115 | 0.238 | NA | 0.000 | 0.000 | 0.000 |
| 0xreviewer_evidence_survey | 0.583 | 0.418 | 0.861 | 0.100 | 0.250 | 0.143 | 0.061 |
