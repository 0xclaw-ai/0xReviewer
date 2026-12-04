# RepoExec + DevEval + AppWorld adapted external benchmark

> Atomic claim verification only. Native task correctness is not treated as CEM.

## overall

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xreviewer_atomic | 0.875 (0.811-0.919) | 0.611 | 1.000 | 0.846 | 0.917 | 0.880 | 12 (0.167) | 0 |
| deepseek_text_only | 0.424 (0.346-0.505) | 0.314 | 0.743 | 0.526 | 0.694 | 0.599 | 45 (0.625) | 0 |
| deepseek_metadata | 0.104 (0.064-0.165) | 0.092 | 0.097 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| deepseek_readonly_agent | 0.639 (0.558-0.713) | 0.436 | 1.000 | 0.767 | 0.458 | 0.574 | 10 (0.139) | 0 |

## repoexec

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xreviewer_atomic | 0.958 (0.860-0.988) | 0.654 | 1.000 | 0.926 | 1.000 | 0.962 | 2 (0.087) | 0 |
| deepseek_text_only | 0.500 (0.364-0.636) | 0.373 | 0.750 | 0.654 | 0.680 | 0.667 | 9 (0.391) | 0 |
| deepseek_metadata | 0.083 (0.033-0.196) | 0.089 | 0.125 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| deepseek_readonly_agent | 0.771 (0.635-0.867) | 0.523 | 1.000 | 0.941 | 0.640 | 0.762 | 1 (0.043) | 0 |

## deveval

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xreviewer_atomic | 0.667 (0.525-0.783) | 0.505 | 1.000 | 0.655 | 0.760 | 0.704 | 10 (0.435) | 0 |
| deepseek_text_only | 0.479 (0.345-0.617) | 0.352 | 0.792 | 0.528 | 0.760 | 0.623 | 17 (0.739) | 0 |
| deepseek_metadata | 0.229 (0.133-0.365) | 0.183 | 0.167 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| deepseek_readonly_agent | 0.375 (0.252-0.516) | 0.268 | 1.000 | 0.385 | 0.200 | 0.263 | 8 (0.348) | 0 |

## appworld

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xreviewer_atomic | 1.000 (0.926-1.000) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 (0.000) | 0 |
| deepseek_text_only | 0.292 (0.182-0.432) | 0.255 | 0.688 | 0.424 | 0.636 | 0.509 | 19 (0.731) | 0 |
| deepseek_metadata | 0.000 (0.000-0.074) | 0.000 | 0.000 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| deepseek_readonly_agent | 0.771 (0.635-0.867) | 0.753 | 1.000 | 0.923 | 0.545 | 0.686 | 1 (0.038) | 0 |

## Paired exact McNemar versus 0xReviewer

| Scope | Baseline | 0x-only correct | Baseline-only correct | Delta | p |
| --- | --- | ---: | ---: | ---: | ---: |
| overall | deepseek_text_only | 73 | 8 | 0.451 | 2.9773e-14 |
| overall | deepseek_metadata | 121 | 10 | 0.771 | 2.30622e-25 |
| overall | deepseek_readonly_agent | 34 | 0 | 0.236 | 1.16415e-10 |
| repoexec | deepseek_text_only | 22 | 0 | 0.458 | 4.76837e-07 |
| repoexec | deepseek_metadata | 43 | 1 | 0.875 | 5.11591e-12 |
| repoexec | deepseek_readonly_agent | 9 | 0 | 0.188 | 0.00390625 |
| deveval | deepseek_text_only | 17 | 8 | 0.188 | 0.107752 |
| deveval | deepseek_metadata | 30 | 9 | 0.438 | 0.00106502 |
| deveval | deepseek_readonly_agent | 14 | 0 | 0.292 | 0.00012207 |
| appworld | deepseek_text_only | 34 | 0 | 0.708 | 1.16415e-10 |
| appworld | deepseek_metadata | 48 | 0 | 1.000 | 7.10543e-15 |
| appworld | deepseek_readonly_agent | 11 | 0 | 0.229 | 0.000976562 |

Intervals use Wilson 95%; accuracy and paired-difference bootstrap intervals use 10,000 native-task cluster resamples with seed 0.
