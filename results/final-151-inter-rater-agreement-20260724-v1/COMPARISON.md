# Final-151 human-adjudicated evaluation

| Field | Value |
|---|---:|
| Claims | 151 |
| Independent human annotators | 2 |
| Distinct human adjudicator | 1 |
| A/B observed agreement | 0.728477 |
| A/B Cohen's kappa | 0.489234 |
| A/B disagreements adjudicated | 41 |
| Agreement rows preserved | 110 |
| Final SUP / CEM / PART / INC | 85 / 4 / 57 / 5 |
| Frozen-source audit issues | 0 |
| Resolvable evidence pointers | 346 |
| Available projects with implementation evidence | 146 / 147 |

## Human-adjudicated primary accuracy cohort

| Method | Exact | Macro-F1 | Coverage | CEM-P | CEM-R | CEM-F1 | False-CEM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-SUP | 0.535 | 0.174 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| DeepSeek text-only | 0.257 | 0.161 | 0.782 | 0.025 | 0.333 | 0.047 | 0.398 |
| DeepSeek read-only agent | 0.248 | 0.303 | 0.990 | 0.032 | 0.667 | 0.061 | 0.622 |
| Agent-as-a-Judge | 0.396 | 0.310 | 0.822 | 0.047 | 0.667 | 0.087 | 0.418 |
| CodeVisionary | 0.376 | 0.231 | 0.495 | NA | 0.000 | 0.000 | 0.000 |
| CMU Paper Reviewer-style | 0.178 | 0.161 | 0.426 | 0.062 | 0.333 | 0.105 | 0.153 |
| Pure EG router | 0.139 | 0.102 | 0.248 | NA | 0.000 | 0.000 | 0.000 |
| **0xReviewer** | **0.634** | **0.433** | 0.911 | **0.143** | **0.333** | **0.200** | **0.061** |

## Human-adjudicated all-151 aggregation

| Method | Exact | Macro-F1 | Coverage | CEM-P | CEM-R | CEM-F1 | False-CEM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always-SUP | 0.563 | 0.180 | 1.000 | NA | 0.000 | 0.000 | 0.000 |
| DeepSeek text-only | 0.298 | 0.201 | 0.768 | 0.036 | 0.500 | 0.067 | 0.367 |
| DeepSeek read-only agent | 0.305 | 0.372 | 0.974 | 0.035 | 0.750 | 0.067 | 0.558 |
| Agent-as-a-Judge | 0.404 | 0.337 | 0.821 | 0.032 | 0.500 | 0.060 | 0.415 |
| CodeVisionary | 0.411 | 0.262 | 0.497 | NA | 0.000 | 0.000 | 0.000 |
| CMU Paper Reviewer-style | 0.199 | 0.167 | 0.430 | 0.045 | 0.250 | 0.077 | 0.143 |
| Pure EG router | 0.159 | 0.115 | 0.238 | NA | 0.000 | 0.000 | 0.000 |
| **0xReviewer** | **0.583** | **0.418** | 0.861 | **0.100** | **0.250** | **0.143** | **0.061** |

## Inter-rater agreement before adjudication

| Agreement field | n | Agreement | Cohen's kappa |
|---|---:|---:|---:|
| Verdict | 151 | 0.728477 | 0.489234 |
| Disclosure on consensus CEM | 3 | 0.000000 | 0.000000 |
| CEM type on consensus CEM | 3 | 1.000000 | 1.000000 |

| Rater | SUP | CEM | PART | INC |
|---|---:|---:|---:|---:|
| Rater A | 115 | 4 | 26 | 6 |
| Rater B | 78 | 4 | 64 | 5 |
| Adjudicated | 85 | 4 | 57 | 5 |

| Rater A \ Rater B | SUP | CEM | PART | INC |
|---|---:|---:|---:|---:|
| SUP | 77 | 0 | 38 | 0 |
| CEM | 0 | 3 | 1 | 0 |
| PART | 1 | 0 | 25 | 0 |
| INC | 0 | 1 | 0 | 5 |

## Unadjudicated rater sensitivity

| Rater | Method | Exact | Macro-F1 | Coverage | CEM-F1 | False-CEM |
|---|---|---:|---:|---:|---:|---:|
| A | Always-SUP | 0.772 | 0.218 | 1.000 | 0.000 | 0.000 |
| A | DeepSeek text-only | 0.327 | 0.172 | 0.782 | 0.091 | 0.392 |
| A | DeepSeek read-only agent | 0.347 | 0.324 | 0.990 | 0.090 | 0.619 |
| A | Agent-as-a-Judge | 0.376 | 0.278 | 0.822 | 0.128 | 0.412 |
| A | CodeVisionary | 0.386 | 0.174 | 0.495 | 0.000 | 0.000 |
| A | CMU Paper Reviewer-style | 0.178 | 0.156 | 0.426 | 0.100 | 0.155 |
| A | Pure EG router | 0.178 | 0.112 | 0.248 | 0.000 | 0.000 |
| A | 0xReviewer | 0.545 | 0.350 | 0.911 | 0.182 | 0.062 |
| B | Always-SUP | 0.495 | 0.166 | 1.000 | 0.000 | 0.000 |
| B | DeepSeek text-only | 0.238 | 0.156 | 0.782 | 0.047 | 0.398 |
| B | DeepSeek read-only agent | 0.238 | 0.303 | 0.990 | 0.061 | 0.622 |
| B | Agent-as-a-Judge | 0.386 | 0.310 | 0.822 | 0.087 | 0.418 |
| B | CodeVisionary | 0.366 | 0.229 | 0.495 | 0.000 | 0.000 |
| B | CMU Paper Reviewer-style | 0.178 | 0.164 | 0.426 | 0.105 | 0.153 |
| B | Pure EG router | 0.129 | 0.097 | 0.248 | 0.000 | 0.000 |
| B | 0xReviewer | 0.644 | 0.440 | 0.911 | 0.200 | 0.061 |
