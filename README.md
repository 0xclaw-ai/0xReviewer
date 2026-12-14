# 0xReviewer

<div align="center">
  <img src="assets/0xreviewer_combine.png" width="760" alt="0xReviewer" />
</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/aaai27_dark.png" />
    <img src="assets/aaai27_light.png" height="56" alt="AAAI 2027, the 41st Annual AAAI Conference on Artificial Intelligence" />
  </picture>
</p>
<p align="center"><strong>Invocation-grounded review of claim execution mismatch</strong></p>

<hr>

<p align="center">
  <a href="https://0xclaw-ai.github.io/0xReviewer"><img src="https://img.shields.io/badge/AAAI%202027-Accepted-7c3aed" alt="AAAI 2027: Accepted" /></a>
  <a href="https://python.org"><img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python: 3.13" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License: MIT" /></a>
  <a href="https://discord.gg/rdnYEVdRHe"><img src="https://img.shields.io/badge/Discord-Join%20Us-5865F2?logo=discord&logoColor=white" alt="Discord: Join Us" /></a>
</p>
<p align="center">
  <a href="https://0xclaw-ai.github.io/0xReviewer">🌐 Website</a> ·
  <a href="https://youtu.be/alFOaQFQYFA">🎬 Demo video</a> ·
  <a href="docs/REPRODUCE.md">🔁 Reproduce</a> ·
  <a href="docs/DATA_CARD.md">🗂️ Data card</a> ·
  <a href="#citation">📚 BibTeX</a>
</p>

## Introduction

**Does a submission actually run the model, SDK or contract it claims to use?**
A pitch can name a dependency while the repository holds only an unused import, a hardcoded
output in place of the call, or no corresponding code. We call this failure *claim execution
mismatch* (CEM).

<div align="center">
  <img src="assets/pipeline.png" width="100%" alt="0xReviewer pipeline: claim extraction, claim routing, execution verification and claim verdict" />
</div>

0xReviewer splits a pitch into atomic dependency claims and checks each one against on-chain
records, dynamic traces or static code. A static mismatch verdict requires a valid, uniquely
resolved and fully inspected target code region (the Evidence Completeness Gate); without one
the reviewer returns inconclusive. A language model proposes claims and search terms but does
not assign verdicts. Grounded Probe Admission admits a new probe only if it improves accuracy
on a disjoint validation set without introducing a false mismatch.

## 📰 News

- **Dec 2026** 🎬 The [demo video](https://youtu.be/alFOaQFQYFA) and [project website](https://0xclaw-ai.github.io/0xReviewer) are online.
- **Dec 2026** 📦 Code, labels and sealed predictions are released.
- **Dec 2026** 🎉 0xReviewer was accepted to [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/), the 41st Annual AAAI Conference on Artificial Intelligence!

## 👾 Demo Video

<div align="center">
  <a href="https://youtu.be/alFOaQFQYFA">
    <img src="https://img.youtube.com/vi/alFOaQFQYFA/maxresdefault.jpg" alt="0xReviewer Demo Video" width="80%" />
  </a>
</div>

## Results

Controlled evaluation on 144 claims sampled evenly from RepoExec, DevEval and AppWorld
(selected rows of Table 2):

| Method | Exact ↑ | Macro-F1 ↑ | CEM-F1 ↑ | False-CEM ↓ | Coverage ↑ |
| --- | :---: | :---: | :---: | :---: | :---: |
| Scalpel | 0.694 | 0.729 | 0.766 | 0.611 | 0.917 |
| DeepSeek (read-only repository) | 0.639 | 0.436 | 0.574 | 0.139 | 1.000 |
| Agent-as-a-Judge (adapted) | 0.576 | 0.524 | 0.457 | 0.125 | 0.660 |
| **0xReviewer** | **0.958** | **0.970** | **0.957** | **0.000** | 0.917 |

The 0xReviewer row reports a post-hoc corrected rerun on the same sealed inputs, not an
untouched test. On Final-151, 151 claims from real competitive submissions, 0xReviewer has the
lowest observed false-mismatch rate among methods that predict mismatches (6.1% on the
101-claim accuracy cohort) and detects one of the three adjudicated mismatches. Its mismatch
precision there is 1/7, and a mismatch verdict should go to a human reviewer.

## Quick Start

Install the command from PyPI to review a repository:

```bash
pip install 0xreviewer
0xreviewer review path/to/repo --dep openai --dep torch --entry app.py
```

For each claimed dependency, `review` reports whether the entry file invokes it: `SUP`
(invoked), `CEM` (named but never invoked), `PART` (partial or non-production use) or `INC`
(evidence incomplete, so no verdict). It reads source code only and needs no API key. A git URL
is cloned first. Add `--anchor NAME` to bind the claims to one function and `--json` for
machine-readable output.

To reproduce the paper, clone the repository:

```bash
git clone https://github.com/0xclaw-ai/0xReviewer.git
cd 0xReviewer
conda create -n 0xreviewer python=3.13 -y
conda activate 0xreviewer
pip install -e ".[dev]"

0xreviewer reproduce   # recompute every number printed in the paper
0xreviewer demo        # offline demonstration on eight fixtures
```

Neither command needs an API key, network access or a GPU. To rerun predictions, see
[docs/REPRODUCE.md](docs/REPRODUCE.md#rerunning-predictions).

## Reproducing the Paper

| Paper result | Command |
| --- | --- |
| Tables 2–4, S2, S4, S5; Figures S3–S4 | `0xreviewer reproduce --only controlled` |
| Tables S6, S14 | `0xreviewer reproduce --only native` |
| Tables 5, S7, S8, S15 | `0xreviewer reproduce --only final151` |
| Tables S11–S13 | `0xreviewer reproduce --only camera_ready` |
| Appendices F, G and I | `0xreviewer reproduce --only mechanism` |

## Repository Layout

| Path | Contents |
| --- | --- |
| [`0xreviewer/`](0xreviewer) | The reviewer: claims, evidence grounders, completeness gate and probes |
| [`benchmark/`](benchmark) | Controlled 144-claim suite with sealed results of every method |
| [`data/frozen/`](data/frozen) | Final-151 records, pinned commits and human labels |
| [`results/`](results) | Final-151 predictions, scores and agreement |
| [`experiments/`](experiments) | Reproduction script and experiment catalog |

## License

Code and logo: [MIT](LICENSE), copyright 2026 0xClaw Team. Benchmark-derived records keep the
terms of their sources; see the [data card](docs/DATA_CARD.md).

## Citation

The 0xReviewer BibTeX entry will be added once the paper is publicly available. Our earlier
work, [0xClaw](https://github.com/0xclaw-ai/0xClaw):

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
<sub>From the 0xClaw Team · join the community on <a href="https://discord.gg/rdnYEVdRHe">Discord</a></sub>
</div>
