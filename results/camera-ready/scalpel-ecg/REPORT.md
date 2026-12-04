# E1: matched Scalpel ECG replay

Completed; post-hoc, same 144 sealed claims, no model calls.

```text
method,n,exact,macro_f1,cem_f1,false_cem,coverage,tp,fp,fn,tn
0xreviewer_original,144,0.958333333,0.969634231,0.956521739,0.000000000,0.916666667,66,0,6,72
scalpel_original,144,0.694444444,0.729003359,0.765957447,0.611111111,0.916666667,72,44,0,28
scalpel_plus_ecg,144,0.694444444,0.729003359,0.765957447,0.611111111,0.916666667,72,44,0,28
scalpel_plus_ecg_unresolved_abstention,144,0.270833333,0.290719795,0.265060241,0.000000000,0.187500000,11,0,61,72
```

Original candidate artifacts and original Scalpel analysis-source hashes matched on all 144 cases. Only post-processing is changed; original edges and matcher are retained. The literal ECG result is the matched-condition comparison. The extra unresolved-call abstention variant is a separately disclosed sensitivity check, not the submitted ECG and not a call-graph soundness certificate.

Prediction time: 1.372 s; scoring time: 2.339 s.

```json
{
  "scalpel_original": {
    "cem->cem": 116,
    "sup->sup": 16,
    "inc->inc": 12
  },
  "scalpel_plus_ecg": {
    "cem->cem": 116,
    "sup->sup": 16,
    "inc->inc": 12
  },
  "scalpel_plus_ecg_unresolved_abstention": {
    "cem->inc": 105,
    "sup->sup": 16,
    "inc->inc": 12,
    "cem->cem": 11
  }
}
```
