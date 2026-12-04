# Final-151 three-label sensitivity

No model was rerun. Every value is recomputed from the same sealed predictions.

## accuracy

| method | rater_a_exact_accuracy | rater_b_exact_accuracy | adjudicated_exact_accuracy | rater_a_macro_f1 | rater_b_macro_f1 | adjudicated_macro_f1 | rater_a_cem_f1 | rater_b_cem_f1 | adjudicated_cem_f1 |
|---|---|---|---|---|---|---|---|---|---|
| 0xreviewer_evidence_survey | 0.544554 | 0.643564 | 0.633663 | 0.350140 | 0.439957 | 0.432750 | 0.181818 | 0.200000 | 0.200000 |
| agent_as_a_judge_full_repository | 0.376238 | 0.386139 | 0.396040 | 0.278279 | 0.310447 | 0.310344 | 0.127660 | 0.086957 | 0.086957 |
| always_sup | 0.772277 | 0.495050 | 0.534653 | 0.217877 | 0.165563 | 0.174194 | 0.000000 | 0.000000 | 0.000000 |
| cmu_paper_reviewer_cem_adapter | 0.178218 | 0.178218 | 0.178218 | 0.155988 | 0.164014 | 0.160786 | 0.100000 | 0.105263 | 0.105263 |
| codevisionary_full_repository | 0.386139 | 0.366337 | 0.376238 | 0.174330 | 0.229158 | 0.231045 | 0.000000 | 0.000000 | 0.000000 |
| deepseek_readonly_agent | 0.346535 | 0.237624 | 0.247525 | 0.323837 | 0.302508 | 0.302697 | 0.089552 | 0.060606 | 0.060606 |
| deepseek_text_only | 0.326733 | 0.237624 | 0.257426 | 0.171766 | 0.156057 | 0.161493 | 0.090909 | 0.046512 | 0.046512 |
| pure_eg_router | 0.178218 | 0.128713 | 0.138614 | 0.111879 | 0.097269 | 0.102147 | 0.000000 | 0.000000 | 0.000000 |

## all

| method | rater_a_exact_accuracy | rater_b_exact_accuracy | adjudicated_exact_accuracy | rater_a_macro_f1 | rater_b_macro_f1 | adjudicated_macro_f1 | rater_a_cem_f1 | rater_b_cem_f1 | adjudicated_cem_f1 |
|---|---|---|---|---|---|---|---|---|---|
| 0xreviewer_evidence_survey | 0.523179 | 0.596026 | 0.582781 | 0.353043 | 0.428671 | 0.418213 | 0.142857 | 0.142857 | 0.142857 |
| agent_as_a_judge_full_repository | 0.403974 | 0.390728 | 0.403974 | 0.339686 | 0.332384 | 0.336648 | 0.089552 | 0.059701 | 0.059701 |
| always_sup | 0.761589 | 0.516556 | 0.562914 | 0.216165 | 0.170306 | 0.180085 | 0.000000 | 0.000000 | 0.000000 |
| cmu_paper_reviewer_cem_adapter | 0.218543 | 0.198675 | 0.198675 | 0.175421 | 0.171083 | 0.166754 | 0.076923 | 0.076923 | 0.076923 |
| codevisionary_full_repository | 0.430464 | 0.403974 | 0.410596 | 0.242509 | 0.260822 | 0.262378 | 0.000000 | 0.000000 | 0.000000 |
| deepseek_readonly_agent | 0.384106 | 0.284768 | 0.304636 | 0.360922 | 0.367648 | 0.371729 | 0.067416 | 0.067416 | 0.067416 |
| deepseek_text_only | 0.357616 | 0.278146 | 0.298013 | 0.202590 | 0.197101 | 0.201149 | 0.066667 | 0.066667 | 0.066667 |
| pure_eg_router | 0.192053 | 0.152318 | 0.158940 | 0.116544 | 0.112810 | 0.114989 | 0.000000 | 0.000000 | 0.000000 |

## prevalence

| method | rater_a_exact_accuracy | rater_b_exact_accuracy | adjudicated_exact_accuracy | rater_a_macro_f1 | rater_b_macro_f1 | adjudicated_macro_f1 | rater_a_cem_f1 | rater_b_cem_f1 | adjudicated_cem_f1 |
|---|---|---|---|---|---|---|---|---|---|
| 0xreviewer_evidence_survey | 0.480000 | 0.500000 | 0.480000 | 0.299702 | 0.343137 | 0.322222 | 0.000000 | 0.000000 | 0.000000 |
| agent_as_a_judge_full_repository | 0.460000 | 0.400000 | 0.420000 | 0.431410 | 0.368702 | 0.385352 | 0.000000 | 0.000000 | 0.000000 |
| always_sup | 0.740000 | 0.560000 | 0.620000 | 0.212644 | 0.179487 | 0.191358 | 0.000000 | 0.000000 | 0.000000 |
| cmu_paper_reviewer_cem_adapter | 0.300000 | 0.240000 | 0.240000 | 0.202381 | 0.172690 | 0.168625 | 0.000000 | 0.000000 | 0.000000 |
| codevisionary_full_repository | 0.520000 | 0.480000 | 0.480000 | 0.363013 | 0.327951 | 0.332619 | 0.000000 | 0.000000 | 0.000000 |
| deepseek_readonly_agent | 0.460000 | 0.380000 | 0.420000 | 0.375576 | 0.413249 | 0.423525 | 0.000000 | 0.086957 | 0.086957 |
| deepseek_text_only | 0.420000 | 0.360000 | 0.380000 | 0.243408 | 0.266019 | 0.267393 | 0.000000 | 0.117647 | 0.117647 |
| pure_eg_router | 0.220000 | 0.200000 | 0.200000 | 0.124289 | 0.142857 | 0.140415 | 0.000000 | 0.000000 | 0.000000 |
