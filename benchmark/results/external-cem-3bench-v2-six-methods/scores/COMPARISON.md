# Six-method RepoExec + DevEval + AppWorld comparison

> Post-hoc baseline extension: v1 gold was already visible before the two external methods were added. Their code/prompts predate this benchmark and were hash-bound before prediction. Treat inferential comparisons as exploratory.

> Agent-as-a-Judge and CodeVisionary are CEM task adaptations of published workflows, not native-task reproductions.

## overall

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xReviewer | 0.875 (0.811-0.919) | 0.611 | 1.000 | 0.846 | 0.917 | 0.880 | 12 (0.167) | 0 |
| DeepSeek text-only | 0.424 (0.346-0.505) | 0.314 | 0.743 | 0.526 | 0.694 | 0.599 | 45 (0.625) | 0 |
| DeepSeek metadata | 0.104 (0.064-0.165) | 0.092 | 0.097 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| DeepSeek read-only agent | 0.639 (0.558-0.713) | 0.436 | 1.000 | 0.767 | 0.458 | 0.574 | 10 (0.139) | 0 |
| Agent-as-a-Judge | 0.576 (0.495-0.654) | 0.524 | 0.660 | 0.727 | 0.333 | 0.457 | 9 (0.125) | 1 |
| CodeVisionary | 0.444 (0.366-0.526) | 0.367 | 0.451 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |

## repoexec

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xReviewer | 0.958 (0.860-0.988) | 0.654 | 1.000 | 0.926 | 1.000 | 0.962 | 2 (0.087) | 0 |
| DeepSeek text-only | 0.500 (0.364-0.636) | 0.373 | 0.750 | 0.654 | 0.680 | 0.667 | 9 (0.391) | 0 |
| DeepSeek metadata | 0.083 (0.033-0.196) | 0.089 | 0.125 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| DeepSeek read-only agent | 0.771 (0.635-0.867) | 0.523 | 1.000 | 0.941 | 0.640 | 0.762 | 1 (0.043) | 0 |
| Agent-as-a-Judge | 0.542 (0.403-0.674) | 0.469 | 0.646 | 0.714 | 0.400 | 0.513 | 4 (0.174) | 1 |
| CodeVisionary | 0.417 (0.288-0.557) | 0.328 | 0.479 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |

## deveval

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xReviewer | 0.667 (0.525-0.783) | 0.505 | 1.000 | 0.655 | 0.760 | 0.704 | 10 (0.435) | 0 |
| DeepSeek text-only | 0.479 (0.345-0.617) | 0.352 | 0.792 | 0.528 | 0.760 | 0.623 | 17 (0.739) | 0 |
| DeepSeek metadata | 0.229 (0.133-0.365) | 0.183 | 0.167 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| DeepSeek read-only agent | 0.375 (0.252-0.516) | 0.268 | 1.000 | 0.385 | 0.200 | 0.263 | 8 (0.348) | 0 |
| Agent-as-a-Judge | 0.562 (0.423-0.693) | 0.569 | 0.667 | 0.727 | 0.320 | 0.444 | 3 (0.130) | 0 |
| CodeVisionary | 0.438 (0.307-0.577) | 0.400 | 0.396 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |

## appworld

| Method | Exact (Wilson 95%) | Macro F1 | Coverage | CEM P | CEM R | CEM F1 | False-CEM | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0xReviewer | 1.000 (0.926-1.000) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 (0.000) | 0 |
| DeepSeek text-only | 0.292 (0.182-0.432) | 0.255 | 0.688 | 0.424 | 0.636 | 0.509 | 19 (0.731) | 0 |
| DeepSeek metadata | 0.000 (0.000-0.074) | 0.000 | 0.000 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |
| DeepSeek read-only agent | 0.771 (0.635-0.867) | 0.753 | 1.000 | 0.923 | 0.545 | 0.686 | 1 (0.038) | 0 |
| Agent-as-a-Judge | 0.625 (0.484-0.748) | 0.680 | 0.667 | 0.750 | 0.273 | 0.400 | 2 (0.077) | 0 |
| CodeVisionary | 0.479 (0.345-0.617) | 0.469 | 0.479 | NA | 0.000 | 0.000 | 0 (0.000) | 0 |

## Paired exact McNemar versus 0xReviewer

| Scope | Baseline | 0x-only correct | Baseline-only correct | Delta | Bootstrap 95% | p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| overall | DeepSeek text-only | 73 | 8 | 0.451 | 0.338 to 0.556 | 2.9773e-14 |
| overall | DeepSeek metadata | 121 | 10 | 0.771 | 0.648 to 0.874 | 2.30622e-25 |
| overall | DeepSeek read-only agent | 34 | 0 | 0.236 | 0.167 to 0.319 | 1.16415e-10 |
| overall | Agent-as-a-Judge | 52 | 9 | 0.299 | 0.194 to 0.392 | 1.8028e-08 |
| overall | CodeVisionary | 74 | 12 | 0.431 | 0.306 to 0.545 | 4.68976e-12 |
| repoexec | DeepSeek text-only | 22 | 0 | 0.458 | 0.303 to 0.603 | 4.76837e-07 |
| repoexec | DeepSeek metadata | 43 | 1 | 0.875 | 0.735 to 1.000 | 5.11591e-12 |
| repoexec | DeepSeek read-only agent | 9 | 0 | 0.188 | 0.085 to 0.353 | 0.00390625 |
| repoexec | Agent-as-a-Judge | 21 | 1 | 0.417 | 0.258 to 0.576 | 1.09673e-05 |
| repoexec | CodeVisionary | 28 | 2 | 0.542 | 0.365 to 0.724 | 8.67993e-07 |
| deveval | DeepSeek text-only | 17 | 8 | 0.188 | 0.000 to 0.381 | 0.107752 |
| deveval | DeepSeek metadata | 30 | 9 | 0.438 | 0.188 to 0.673 | 0.00106502 |
| deveval | DeepSeek read-only agent | 14 | 0 | 0.292 | 0.167 to 0.419 | 0.00012207 |
| deveval | Agent-as-a-Judge | 13 | 8 | 0.104 | -0.068 to 0.275 | 0.38331 |
| deveval | CodeVisionary | 21 | 10 | 0.229 | -0.020 to 0.477 | 0.0707555 |
| appworld | DeepSeek text-only | 34 | 0 | 0.708 | 0.560 to 0.846 | 1.16415e-10 |
| appworld | DeepSeek metadata | 48 | 0 | 1.000 | 1.000 to 1.000 | 7.10543e-15 |
| appworld | DeepSeek read-only agent | 11 | 0 | 0.229 | 0.116 to 0.375 | 0.000976562 |
| appworld | Agent-as-a-Judge | 18 | 0 | 0.375 | 0.233 to 0.524 | 7.62939e-06 |
| appworld | CodeVisionary | 25 | 0 | 0.521 | 0.360 to 0.689 | 5.96046e-08 |

## Provider accounting

| Method | Calls | Completed | Errors | Total tokens | Served model |
| --- | ---: | ---: | ---: | ---: | --- |
| 0xReviewer | 0 | 0 | 0 | 0 | deterministic |
| DeepSeek text-only | 144 | 144 | 0 | 50856 | deepseek-v4-flash |
| DeepSeek metadata | 144 | 144 | 0 | 49971 | deepseek-v4-flash |
| DeepSeek read-only agent | 144 | 144 | 0 | 216910 | deepseek-v4-flash |
| Agent-as-a-Judge | 431 | 430 | 1 | 602027 | deepseek-v4-flash |
| CodeVisionary | 864 | 864 | 0 | 1383067 | deepseek-v4-flash |

Intervals use Wilson 95%; accuracy and paired-difference bootstrap intervals use 10,000 native-task cluster resamples with seed 0.
