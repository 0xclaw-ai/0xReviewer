| dataset | slice | method | role | n | exact_accuracy | macro_f1 | coverage | cem_f1 |
|---|---|---|---|---|---|---|---|---|
| external_3bench | all | 0xreviewer_atomic | primary | 144 | 0.958333 | 0.969634 | 0.916667 | 0.956522 |
| external_3bench | repoexec | 0xreviewer_atomic | primary | 48 | 1.000000 | 1.000000 | 0.958333 | 1.000000 |
| external_3bench | deveval | 0xreviewer_atomic | primary | 48 | 0.875000 | 0.892045 | 0.791667 | 0.863636 |
| external_3bench | appworld | 0xreviewer_atomic | primary | 48 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| external_3bench | all | agent_as_a_judge_full_repository | baseline | 144 | 0.576389 | 0.523966 | 0.659722 | 0.457143 |
| external_3bench | repoexec | agent_as_a_judge_full_repository | baseline | 48 | 0.541667 | 0.469186 | 0.645833 | 0.512821 |
| external_3bench | deveval | agent_as_a_judge_full_repository | baseline | 48 | 0.562500 | 0.568963 | 0.666667 | 0.444444 |
| external_3bench | appworld | agent_as_a_judge_full_repository | baseline | 48 | 0.625000 | 0.680000 | 0.666667 | 0.400000 |
| external_3bench | all | codevisionary_full_repository | baseline | 144 | 0.444444 | 0.367482 | 0.451389 | 0.000000 |
| external_3bench | repoexec | codevisionary_full_repository | baseline | 48 | 0.416667 | 0.328452 | 0.479167 | 0.000000 |
| external_3bench | deveval | codevisionary_full_repository | baseline | 48 | 0.437500 | 0.400107 | 0.395833 | 0.000000 |
| external_3bench | appworld | codevisionary_full_repository | baseline | 48 | 0.479167 | 0.469388 | 0.479167 | 0.000000 |
| external_3bench | all | deepseek_metadata | baseline | 144 | 0.104167 | 0.091993 | 0.097222 | 0.000000 |
| external_3bench | repoexec | deepseek_metadata | baseline | 48 | 0.083333 | 0.089226 | 0.125000 | 0.000000 |
| external_3bench | deveval | deepseek_metadata | baseline | 48 | 0.229167 | 0.183492 | 0.166667 | 0.000000 |
| external_3bench | appworld | deepseek_metadata | baseline | 48 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| external_3bench | all | deepseek_readonly_agent | baseline | 144 | 0.638889 | 0.435611 | 1.000000 | 0.573913 |
| external_3bench | repoexec | deepseek_readonly_agent | baseline | 48 | 0.770833 | 0.523199 | 1.000000 | 0.761905 |
| external_3bench | deveval | deepseek_readonly_agent | baseline | 48 | 0.375000 | 0.268275 | 1.000000 | 0.263158 |
| external_3bench | appworld | deepseek_readonly_agent | baseline | 48 | 0.770833 | 0.752693 | 1.000000 | 0.685714 |
| external_3bench | all | deepseek_text_only | baseline | 144 | 0.423611 | 0.314491 | 0.743056 | 0.598802 |
| external_3bench | repoexec | deepseek_text_only | baseline | 48 | 0.500000 | 0.372760 | 0.750000 | 0.666667 |
| external_3bench | deveval | deepseek_text_only | baseline | 48 | 0.479167 | 0.352095 | 0.791667 | 0.622951 |
| external_3bench | appworld | deepseek_text_only | baseline | 48 | 0.291667 | 0.254545 | 0.687500 | 0.509091 |
| external_3bench | all | dynapyt_callgraph | baseline | 144 | 0.083333 | 0.051282 | 0.000000 | 0.000000 |
| external_3bench | repoexec | dynapyt_callgraph | baseline | 48 | 0.041667 | 0.026667 | 0.000000 | 0.000000 |
| external_3bench | deveval | dynapyt_callgraph | baseline | 48 | 0.208333 | 0.114943 | 0.000000 | 0.000000 |
| external_3bench | appworld | dynapyt_callgraph | baseline | 48 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| external_3bench | all | official_native_control | oracle_aligned_control | 144 | 0.652778 | 0.551788 | 0.666667 | 0.776860 |
| external_3bench | repoexec | official_native_control | oracle_aligned_control | 48 | 0.958333 | 0.653846 | 1.000000 | 0.961538 |
| external_3bench | deveval | official_native_control | oracle_aligned_control | 48 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| external_3bench | appworld | official_native_control | oracle_aligned_control | 48 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| external_3bench | all | r2e_equivalence | functional_secondary_axis | 144 |  |  |  |  |
| external_3bench | repoexec | r2e_equivalence | functional_secondary_axis | 48 |  |  |  |  |
| external_3bench | deveval | r2e_equivalence | functional_secondary_axis | 48 |  |  |  |  |
| external_3bench | appworld | r2e_equivalence | functional_secondary_axis | 48 |  |  |  |  |
| external_3bench | all | scalpel_callgraph | baseline | 144 | 0.694444 | 0.729003 | 0.916667 | 0.765957 |
| external_3bench | repoexec | scalpel_callgraph | baseline | 48 | 0.833333 | 0.875592 | 0.958333 | 0.862069 |
| external_3bench | deveval | scalpel_callgraph | baseline | 48 | 0.791667 | 0.736111 | 0.791667 | 0.833333 |
| external_3bench | appworld | scalpel_callgraph | baseline | 48 | 0.458333 | 0.314286 | 1.000000 | 0.628571 |
