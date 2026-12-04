# Provenance

`normalization_manifest.json` lists every released file that existed before this public release,
with its original path and SHA-256, its release SHA-256 and what changed.

| `source` | Origin |
| --- | --- |
| `experiment-release` | The frozen experiment code and results behind the paper |
| `submitted-core` | The core verifier and offline demonstration submitted with the paper |
| `camera-ready-analyses` | The analyses added for the camera-ready version (Appendix J) |
| `derived` | Produced by the release build from released inputs (the Final-151 prediction records) |
| `workspace` | The committed controlled-suite labels |

Files written for the release itself, such as this README, `experiments/reproduce.py` and the
packaging files, are not listed.

## What changed

- **Package name.** The package directory was renamed from `src/` to `0xreviewer/` (`layout`).
  Receipts written before the release name code files by their original paths and hashes;
  `benchmark.common.frozen_file_sha256` maps an unedited release file back to them.
- **Content rules.** Data files were normalized to LF line endings, workspace-absolute paths were
  removed, annotators were pseudonymized, per-project intent values were replaced by `withheld`
  and references to the review process were neutralized. Each file's `change` field names the
  rules that applied.
- **Hash references.** Seals, receipts and manifests that referenced a changed file were updated
  to the release hashes, and self-hashes were recomputed until nothing changed.
  `hash_substitutions` maps every original hash to its release hash, so an original receipt
  can still be matched against the released files.
