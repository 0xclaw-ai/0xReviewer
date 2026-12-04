# 0xReviewer

<div align="center">
  <img src="assets/0xreviewer_logo.png" width="220" alt="0xReviewer" />
</div>

<h3 align="center">AAAI 2027</h3>
<p align="center"><strong>Invocation-grounded review of claim execution mismatch</strong></p>

<hr>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/Paper-AAAI%202027-7c3aed" alt="Paper: AAAI 2027" /></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python: 3.13" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License: MIT" /></a>
  <a href="docs/REPRODUCE.md"><img src="https://img.shields.io/badge/Paper%20numbers-478%2F478%20reproduced-0ea5e9" alt="Paper numbers: 478/478 reproduced" /></a>
</p>
<p align="center">
  <a href="#citation">📚 BibTeX</a> ·
  <a href="docs/REPRODUCE.md">🔁 Reproduce</a> ·
  <a href="docs/DATA_CARD.md">🗂️ Data card</a> ·
  <a href="assets/teaser.pdf">🖼️ Overview figure</a>
</p>
<p align="center">
  Continues <a href="https://github.com/0xclaw-ai/0xClaw">🦞 0xClaw</a> (Findings of EMNLP 2026)
</p>

## Introduction

**Does a submission actually run the model, SDK or contract it claims to use?**
A pitch can name a dependency that the code imports and never calls, calls off the demonstrated
path, or replaces with a hardcoded output. We call this failure *claim execution mismatch* (CEM).
0xReviewer takes one claimed dependency at a time, recovers the code that should contain its
invocation, and reports a mismatch only once that scope is complete; otherwise it abstains.

Every verdict is deterministic: static reachability, dynamic coverage or on-chain evidence. A
language model only normalizes claim language and proposes bounded evidence queries, and it never
decides a verdict or admits a probe. On 144 controlled dependency claims from RepoExec, DevEval and
AppWorld, 0xReviewer answers 138 correctly (macro-F1 0.970) with no false mismatch.

A verdict certifies invocation, not useful effect: a real call whose output is then discarded
still counts as invoked, and on real submissions (Final-151), where mismatches are rare,
0xReviewer recovers one of three and its exact accuracy is not separable from a constant
predictor. The paper reports these limits rather than hiding them.

0xReviewer continues [0xClaw](https://github.com/0xclaw-ai/0xClaw), our autonomous hackathon agent:
0xClaw builds a submission, and 0xReviewer checks whether a submission demonstrably invokes the
dependencies it claims. Hackathons are the testbed for both.

## 📰 News

- **Dec 2026** 📦 Code, labels and sealed predictions released; one command recomputes every
  number printed in the paper.
- **Oct 2026** 📄 Our predecessor [0xClaw](https://github.com/0xclaw-ai/0xClaw) is published in
  [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.415/).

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

`0xreviewer reproduce` checks every prediction seal before it reads a label, recomputes each
value with the scoring code that produced the paper, compares it with the printed value and
exits non-zero on any difference. Scratch output goes to `runs/reproduce/`. Without the console
script, run `python -m experiments.reproduce` from the repository root.

Rerunning predictions instead of scoring the sealed ones needs model keys, the prepared
benchmark inputs and, for the packaged checkers, their own interpreters; copy `.env.example`
to `.env` and see [docs/REPRODUCE.md](docs/REPRODUCE.md#rerunning-predictions).

## Reproducing the Paper

| Paper result | Command | What is recomputed |
| --- | --- | --- |
| Tables 2–4, S2, S4, S5; Figures S3–S4 | `0xreviewer reproduce --only controlled` | Controlled-suite metrics, cluster-bootstrap intervals, McNemar tests, gate ablation, seed sweep |
| Tables S6, S14 | `0xreviewer reproduce --only native` | Native task axes, the Official-Native control, R2E agreement |
| Tables 5, S7, S8, S15 | `0xreviewer reproduce --only final151` | Final-151 scores under each annotator and the adjudicated labels, agreement, detection counts |
| Tables S11–S13 | `0xreviewer reproduce --only camera_ready` | Inert-dependency fixtures rerun, the completeness gate on Scalpel, runtimes |
| Appendices F, G and I | `0xreviewer reproduce --only mechanism` | Offline demonstration, acceptance-gate mechanism pilot |

Each analysis also runs on its own, for example `python -m experiments.inert_dependency` or
`python -m experiments.scalpel_ecg score`; `0xreviewer list` prints the 32 registered experiments
and `0xreviewer run <experiment>` runs one. [docs/REPRODUCE.md](docs/REPRODUCE.md) states which
values are recomputed from released predictions, which are rerun from scratch, and which need
resources outside this repository.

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

If you find our work useful, please cite:

```bibtex
@inproceedings{zhou20270xreviewer,
  title={0xReviewer: Invocation-Grounded Review of Claim Execution Mismatch},
  author={Zhou, Yu and Dou, Xinyuan and Pang, Wei and Song, Junhao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

and the work it continues:

```bibtex
@inproceedings{zhou20260xclaw,
  title={0xClaw: Autonomous Open-ended Agents with Phase-aware Budget Allocation and Temporal Pressure},
  author={Zhou, Yu and Dou, Xinyuan and Cao, Yudong and Song, Junhao},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2026},
  pages={8753--8769},
  year={2026}
}
```

---

<div align="center">
<sub>From the 0xClaw Team · predecessor: <a href="https://github.com/0xclaw-ai/0xClaw">🦞 0xClaw</a></sub>
</div>
