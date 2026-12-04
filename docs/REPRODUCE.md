# Reproducing the paper

`0xreviewer reproduce` (equivalently `python -m experiments.reproduce`) recomputes every number
the paper prints from the released predictions and labels, and compares each with the printed
value listed in [`experiments/paper_numbers.json`](../experiments/paper_numbers.json). It needs no
API key, network access or GPU.

```bash
0xreviewer reproduce                         # all sections
0xreviewer reproduce --quick                 # skip the ten-seed bootstrap sweep
0xreviewer reproduce --only final151 --all   # one section, printing matching values too
```

The run prints one line per section and a final tally of paper values and sealed-result
checks, writes the full comparison to `runs/reproduce/report.json`, and exits non-zero if any
value differs or is missing.

## What the command does

1. **Seals before labels.** The prediction seal of every controlled-suite run (v1 to v5) is
   verified before the reference labels are read, and the labels are checked against the
   SHA-256 commitment in `benchmark/results/external-cem-3bench-v1/prepare_receipt.json`.
2. **The original scoring code.** Metrics come from the functions that produced the paper's
   tables: `benchmark.checker_score._metrics` with the cluster-bootstrap interval of
   `benchmark.reviewer_score`, the exact McNemar test of `benchmark.score`, and
   `0xreviewer.harness.final_provisional_evaluation` for Final-151.
3. **Two comparisons.** Each value is compared with the paper (`kind: paper` in the report), and
   each recomputation is compared with the sealed score file it came from (`kind: sealed`, the
   `*.matches_sealed` rows).

| Section | Paper results | Source |
| --- | --- | --- |
| `controlled` | Tables 2, 3, 4, S2, S4, S5; Section 5.2 text; Figure S3(b) seed sweep; Figure S4(a) variance share | Recomputed from the sealed predictions of the five controlled-suite runs and the committed labels |
| `native` | Tables S6 and S14; R2E agreement | Native metrics read from their sealed result (seal verified); Official-Native and R2E recomputed |
| `final151` | Tables 5, S7, S8 and S15; Section 5.4 text | Recomputed against each annotator's form and the adjudicated labels |
| `camera_ready` | Tables S11, S12 and S13 | Inert-dependency fixtures regenerated and predicted again; Scalpel + ECG scored from its sealed replay; runtimes recomputed from the sealed predictions |
| `mechanism` | Appendices F, G and I | Offline demonstration and the acceptance-gate pilot, both rerun |

The inert-dependency fixtures, the offline demonstration and the gate pilot are rerun from
scratch. Everything else rescores released predictions; no model is called.

## Read from sealed results

Two inputs are read from sealed results instead of being regenerated, because regenerating them
needs resources outside this repository:

- **Native task metrics (Table S6)** need the upstream RepoExec, DevEval and AppWorld assets,
  close to 1 GB in total. `benchmark.native_metric_package` produced
  `benchmark/results/external-native-metrics-v1/metrics.json`; its self-hash is verified.
- **The support-quorum sweep (Table S4, row v)** reruns the reviewer on the prepared candidate
  artifacts at twelve thresholds. The sweep is read from
  `benchmark/results/ablations/quorum-sweep-v1/COMPARISON.csv`.

The Scalpel + ECG replay can be rerun given the prepared inputs (see below):
`python -m experiments.scalpel_ecg predict` checks that it reproduces the sealed predictions
byte for byte.

## Not reproducible from this repository

- **Table S3 and Figure S3(c)**, the planner-backbone comparison, and the planner latency and
  token counts quoted in Appendix J. These are measurements of a hosted model; no raw records
  are released.
- **Figure S4(b)**, the t-SNE layout, is descriptive and prints no number. The PCA variance share
  of Figure S4(a) is recomputed.
- Two descriptive remarks are not checked: the median of two callers that Scalpel resolves from
  an anchor (Section 5.2), and the about 3 s that the inert-dependency run takes (Appendix J).

## Notes on specific values

- **Table S13 rounding.** The table rounds the three-decimal seconds of
  `results/camera-ready/sealed-reanalysis.json` half up. The Agent-as-a-Judge 95th percentile is
  13.28495 s, recorded as 13.285 s and printed as 13.29; rounding the raw value directly gives
  13.28. `reproduce` follows the table.
- **Acceptance-gate pilot.** The sealed summary
  `benchmark/results/ablations/acceptance-gate-mechanism-pilot/COMPARISON.csv` names one admitted
  probe per arm (`hardcoded_output`) and rounds the test delta to 0.2. A rerun admits
  `hardcoded_output` under all three arms and also `discarded_dependency_result` under the two
  deterministic arms, with identical metrics. The paper reports only that the three arms tie at
  F1 1.000, coverage 1.000 and False-CEM 0.000, which the rerun reproduces. `reproduce` therefore
  checks that the sealed probe is among those admitted and that every metric agrees up to
  rounding. The pilot is marked not publication-eligible in its manifest.
- **Withheld intent.** Per-project intent values (deceptive, honest but incomplete, unclear) in
  the annotation forms are replaced by `withheld`; see the [data card](DATA_CARD.md). Verdict
  agreement is unaffected, so `agreement.matches_sealed` compares the verdict metrics of
  `results/final-151-inter-rater-agreement-20260724-v1/IAA.json` only.
- **Line endings.** Some seals were computed over files with Windows line endings. The release
  stores every text file with LF endings and updates each hash reference accordingly; every
  substitution is listed in `provenance/normalization_manifest.json`. `.gitattributes` keeps LF
  endings on checkout, so the seals verify on every platform.

## Rerunning predictions

`0xreviewer list` prints the 32 registered experiments with their status, and
`0xreviewer run <experiment> [-- ARGS]` runs one (`--dry-run` shows the command). Reruns write
new outputs, so compare them with the sealed results rather than replacing them.

| Step | Experiment ids | Needs |
| --- | --- | --- |
| Prepare the controlled suite | `external.prepare` | `pip install -e ".[benchmark]"` and the upstream checkouts and data at the revisions pinned in `benchmark/upstream_manifest.json`, placed under the ignored `benchmark/vendor/`; the label-free inputs go to `benchmark/work/` |
| 0xReviewer on the controlled suite | `external.predict.0xreviewer`, `external.completeness.predict` | Prepared inputs |
| Language-model judges | `external.predict.deepseek`, `external.predict.agent_judges`, `reviewer.predict` | `DEEPSEEK_API_KEY` in `.env` |
| Packaged checkers | `external.checkers.environment`, `external.checkers.predict`, `external.checkers.r2e` | Separate interpreters in `SCALPEL_PYTHON`, `DYNAPYT_PYTHON` and `R2E_PYTHON`; Dockerfiles in `benchmark/docker/` |
| Final-151 predictions | `final151.predict`, `final151.checkers.predict` | Network access to the pinned repositories (`GITHUB_TOKEN` recommended) and model keys |
| Scoring | `external.score`, `external.score.agent_judges`, `checkers.score`, `reviewer.score`, `final151.score` | Released labels only |

The language-model judges run at temperature zero but remain subject to provider drift, so their
reruns can differ from the sealed predictions. 0xReviewer's verdicts are deterministic.
