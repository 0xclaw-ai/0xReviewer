# Data card

The release holds two evaluation sets. Both are scored per atomic claim: one claimed dependency
of one submission, with the verdict `sup` (supported), `cem` (claim execution mismatch), `part`
(partial support) or `inc` (inconclusive).

## Controlled suite (144 claims)

| | RepoExec | DevEval | AppWorld | Total |
| --- | ---: | ---: | ---: | ---: |
| Claims | 48 | 48 | 48 | 144 |
| Native task clusters | 14 | 32 | 18 | 64 |
| `sup` / `cem` / `inc` | 21 / 25 / 2 | 13 / 25 / 10 | 26 / 22 / 0 | 60 / 72 / 12 |

- **Labels** are derived by a deterministic adapter from artifacts the benchmarks publish (the
  reference implementation, or AppWorld's log of calls that fired) and committed by SHA-256
  before scoring: `benchmark/labels/gold.jsonl`, committed in
  `benchmark/results/external-cem-3bench-v1/prepare_receipt.json`. The suite is balanced for
  diagnostic power and is not a prevalence estimate.
- **Predictions** of every method, with seals and receipts, are in `benchmark/results/`.
- **Upstream material is not redistributed.** The upstream revisions and licenses are recorded in
  `benchmark/upstream_manifest.json`: RepoExec (MIT), DevEval (dataset CC BY 4.0; the repository
  declares no license, so none of its contents is shipped) and AppWorld (Apache 2.0, with a
  requirement that protected data be redistributed only in encrypted form). Released artifacts
  contain case identifiers, hashes, verdicts and evidence pointers, not task text, API plaintext
  or upstream source.

## Final-151 (151 claims from real competitive submissions)

- **Population.** 186 claims from public hackathon submissions; 35 form a frozen development
  split, which leaves 151. Of those, 101 form the accuracy cohort and 50 are a random sample
  drawn with seed 20260722 and frozen before predictions were run
  (`data/frozen/final-eval-v2/cohort_assignments.jsonl`).
- **Labels.** Two annotators labeled every claim independently, without access to predictions,
  method outputs or earlier labels, inspecting only the project page and the commit pinned before
  the submission deadline. A third annotator adjudicated all 41 disagreements. Adjudicated
  counts are 85 `sup`, 57 `part`, 4 `cem` and 5 `inc`. Agreement is 72.8% (Cohen's
  κ = 0.489).
- **Released.** Label-free prediction records (`prediction_records.jsonl`: project, event,
  public project and repository URLs, and the claimed dependency), cohort assignments,
  submission-time commit pins, both annotation forms, the adjudicated form and the adjudication
  record, with receipts, all under `data/frozen/final-eval-v2/`. Predictions and scores are in
  `results/` and `benchmark/results/final-151-*`.

### What is withheld

- **Source snapshots.** Submissions stay at their original hosts under their own licenses; the
  release ships URLs, pinned commit hashes and provenance hashes instead of copies.
- **Intent.** For mismatch rows the annotators also recorded whether the gap looked deceptive,
  honest but incomplete or unclear. Those values are replaced by `withheld`; the verdict and
  mismatch type remain.
- **Annotator identities.** Annotators appear as `human-rater-a`, `human-rater-b` and
  `human-third-adjudicator`.
- **The original 186-row source form.** It also covers the development split and carries legacy
  label columns. Its label-free projection for the 151 evaluated claims is
  `prediction_records.jsonl`, whose receipt pins the hash the Final-151 predictions were run on.

## Intended use

The labels describe whether a demonstrated path invokes a claimed dependency at a pinned commit.
They are not findings about a team's intent or conduct, and at the precision reported in the
paper a `cem` verdict calls for human review before any conclusion. Use the data to evaluate
claim-verification methods, not to judge or rank the teams whose public submissions it
references.
