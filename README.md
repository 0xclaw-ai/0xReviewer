# 0xReviewer

<div align="center">
  <img src="assets/0xreviewer_logo.png" width="200" alt="0xReviewer" />
</div>

<h3 align="center">AAAI 2027</h3>
<p align="center"><strong>Invocation-grounded review of claim execution mismatch</strong></p>

<hr>

<p align="center">
  <a href="https://0xclaw-ai.github.io/0xReviewer"><img src="https://img.shields.io/badge/Paper-AAAI%202027-7c3aed" alt="Paper: AAAI 2027" /></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python: 3.13" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License: MIT" /></a>
  <a href="docs/REPRODUCE.md"><img src="https://img.shields.io/badge/Paper%20numbers-478%2F478%20reproduced-0ea5e9" alt="Paper numbers: 478/478 reproduced" /></a>
</p>
<p align="center">
  <a href="https://0xclaw-ai.github.io/0xReviewer">🌐 Website</a> ·
  <a href="https://youtu.be/alFOaQFQYFA">🎬 Demo video</a> ·
  <a href="docs/REPRODUCE.md">🔁 Reproduce</a> ·
  <a href="docs/DATA_CARD.md">🗂️ Data card</a> ·
  <a href="#citation">📚 Citation</a>
</p>

## Introduction

**Does a submission actually run the model, SDK or contract it claims to use?**
A pitch can name a dependency that the repository only imports, never calls, or replaces with a
hardcoded output. We call this failure *claim execution mismatch* (CEM). 0xReviewer is an agent
for claim-to-invocation verification: it splits a pitch into atomic dependency claims, routes
each claim to on-chain records, dynamic traces or static code, and returns one verdict per claim
(supported, mismatch, partial or inconclusive) with evidence pointers for human review.

<div align="center">
  <img src="assets/pipeline.png" width="100%" alt="0xReviewer pipeline: claim extraction, claim routing, execution verification and claim verdict" />
</div>

- **Evidence Completeness Gate (ECG).** A static mismatch needs a valid, uniquely resolved and
  fully inspected target code region. Otherwise 0xReviewer abstains with a reason code.
- **Deterministic verdicts.** A language model proposes claims and search terms. It never
  assigns a verdict.
- **Grounded Probe Admission (GPA).** A new probe is admitted only if deterministic execution
  checks show higher accuracy on a disjoint validation set with no new false mismatch.

## 📰 News

- **Dec 2026** 🎉 0xReviewer was accepted to AAAI 2027!
- **Dec 2026** 🎬 The [demo video](https://youtu.be/alFOaQFQYFA) and the [project website](https://0xclaw-ai.github.io/0xReviewer) are online.
- **Dec 2026** 📦 Code, labels and sealed predictions are released; one command recomputes every number printed in the paper.

## 👾 Demo Video

<div align="center">
  <a href="https://youtu.be/alFOaQFQYFA">
    <img src="https://img.youtube.com/vi/alFOaQFQYFA/maxresdefault.jpg" alt="0xReviewer Demo Video" width="80%" />
  </a>
</div>

## Results

On 144 controlled claims sampled evenly from RepoExec, DevEval and AppWorld, 0xReviewer
classifies 138 correctly and reports no false mismatch:

| Method | Exact ↑ | Macro-F1 ↑ | CEM-F1 ↑ | False-CEM ↓ | Coverage ↑ |
| --- | :---: | :---: | :---: | :---: | :---: |
| Scalpel (static call graph) | 0.694 | 0.729 | 0.766 | 0.611 | 0.917 |
| DeepSeek (read-only repository) | 0.639 | 0.436 | 0.574 | 0.139 | 1.000 |
| Agent-as-a-Judge (adapted) | 0.576 | 0.524 | 0.457 | 0.125 | 0.660 |
| **0xReviewer** | **0.958** | **0.970** | **0.957** | **0.000** | 0.917 |

The 0xReviewer row is the post-hoc corrected ECG rerun on the same sealed inputs; the paper
reports all eight baselines and the original run (0.875 exact accuracy, 0.167 False-CEM). These
decisions use static evidence, which establishes a call site and not a runtime invocation.

On Final-151, claims from real competitive submissions with adjudicated human labels,
mismatches are rare (2.6%). On its 101-claim accuracy cohort, 0xReviewer has the lowest observed
false-mismatch rate among methods that predict mismatches (6.1%) and recovers one of three
mismatches. Its exact accuracy (0.634) does not differ significantly from a constant predictor
(*p* = 0.154), so a mismatch verdict still warrants human review.

## Quick Start

Clone the repository and install it in a Python 3.13 environment:

```bash
git clone https://github.com/0xclaw-ai/0xReviewer.git
cd 0xReviewer
conda create -n 0xreviewer python=3.13 -y
conda activate 0xreviewer
pip install -e ".[dev]"
```

Recompute the paper's numbers and run the offline demonstration. Neither needs an API key,
network access or a GPU:

```bash
0xreviewer reproduce           # every printed value, under a minute on a laptop
0xreviewer reproduce --quick   # the same without the ten-seed bootstrap sweep
0xreviewer demo                # offline mechanism demonstration on eight fixtures
pytest                         # the test suite
```

`0xreviewer reproduce` verifies every prediction seal before it reads a label, recomputes each
value with the scoring code that produced the paper, and exits non-zero on any difference.
Rerunning predictions needs model keys and the prepared benchmark inputs: copy `.env.example`
to `.env` and see [docs/REPRODUCE.md](docs/REPRODUCE.md#rerunning-predictions).

## Reproducing the Paper

| Paper result | Command | What is recomputed |
| --- | --- | --- |
| Tables 2–4, S2, S4, S5; Figures S3–S4 | `0xreviewer reproduce --only controlled` | Controlled-suite metrics, cluster-bootstrap intervals, McNemar tests, gate ablation, seed sweep |
| Tables S6, S14 | `0xreviewer reproduce --only native` | Native task metrics, the Official-Native control, R2E agreement |
| Tables 5, S7, S8, S15 | `0xreviewer reproduce --only final151` | Final-151 scores under each annotator and the adjudicated labels, agreement, detection counts |
| Tables S11–S13 | `0xreviewer reproduce --only camera_ready` | Inert-dependency fixtures rerun, the completeness gate on Scalpel, runtimes |
| Appendices F, G and I | `0xreviewer reproduce --only mechanism` | Offline demonstration, acceptance-gate mechanism pilot |

`0xreviewer list` prints the 32 registered experiments and `0xreviewer run <experiment>` runs
one. [docs/REPRODUCE.md](docs/REPRODUCE.md) states which values are recomputed from released
predictions, which are rerun from scratch, and which need resources outside this repository.

## Repository Layout

| Path | Contents |
| --- | --- |
| [`0xreviewer/`](0xreviewer) | The reviewer: claim schema, evidence grounders (static, dynamic, JavaScript/TypeScript, on-chain), completeness gate, probes and the bounded agentic reviewer |
| [`benchmark/`](benchmark) | The controlled 144-claim suite: adapters, runners, scorers and sealed results of every method |
| [`data/frozen/`](data/frozen) | Final-151: label-free prediction records, cohort assignments, pinned commits, annotation forms and adjudicated labels |
| [`results/`](results) | Final-151 predictions and scores, inter-rater agreement, and the camera-ready analyses |
| [`experiments/`](experiments) | `reproduce.py`, the camera-ready analyses and the experiment catalog |
| [`provenance/`](provenance) | SHA-256 manifest mapping every released file to its original |
| [`tests/`](tests) | Unit, regression and reproduction tests |

## License

Code and logo: [MIT](LICENSE), copyright 2026 0xClaw Team. Benchmark-derived records keep
the terms of RepoExec, DevEval and AppWorld, and third-party submissions stay at their original
hosts: the release ships identifiers, labels, pinned commits and hashes rather than copies of
their source. See the [data card](docs/DATA_CARD.md).

## Citation

0xReviewer will appear at AAAI 2027. The BibTeX entry will be added here once the paper is
publicly available.

---

<div align="center">
<sub>From the 0xClaw Team · see also 🦞 <a href="https://github.com/0xclaw-ai/0xClaw">0xClaw</a> (Findings of EMNLP 2026), our autonomous hackathon agent</sub>
</div>
