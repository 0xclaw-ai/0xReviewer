# 六方法外部 benchmark 对照摘要

> 这是在 v1 评分后应用户要求增加的 post-hoc baseline extension。两套外部方法的实现和 prompts 在本 benchmark 之前已用于 Final-151，并在预测前绑定哈希；但由于 gold 已揭示，统计推断仍应标为探索性。

> Agent-as-a-Judge 与 CodeVisionary 是公开论文工作流的 CEM 任务适配，不是其原论文 native task reproduction。

| 范围 | 方法 | 无条件准确率 | Macro-F1 | 非 INC 覆盖率 | CEM-F1 | False-CEM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| overall | 0xReviewer | 0.875 | 0.611 | 1.000 | 0.880 | 12 |
| overall | DeepSeek text-only | 0.424 | 0.314 | 0.743 | 0.599 | 45 |
| overall | DeepSeek metadata | 0.104 | 0.092 | 0.097 | 0.000 | 0 |
| overall | DeepSeek read-only agent | 0.639 | 0.436 | 1.000 | 0.574 | 10 |
| overall | Agent-as-a-Judge | 0.576 | 0.524 | 0.660 | 0.457 | 9 |
| overall | CodeVisionary | 0.444 | 0.367 | 0.451 | 0.000 | 0 |
| repoexec | 0xReviewer | 0.958 | 0.654 | 1.000 | 0.962 | 2 |
| repoexec | DeepSeek text-only | 0.500 | 0.373 | 0.750 | 0.667 | 9 |
| repoexec | DeepSeek metadata | 0.083 | 0.089 | 0.125 | 0.000 | 0 |
| repoexec | DeepSeek read-only agent | 0.771 | 0.523 | 1.000 | 0.762 | 1 |
| repoexec | Agent-as-a-Judge | 0.542 | 0.469 | 0.646 | 0.513 | 4 |
| repoexec | CodeVisionary | 0.417 | 0.328 | 0.479 | 0.000 | 0 |
| deveval | 0xReviewer | 0.667 | 0.505 | 1.000 | 0.704 | 10 |
| deveval | DeepSeek text-only | 0.479 | 0.352 | 0.792 | 0.623 | 17 |
| deveval | DeepSeek metadata | 0.229 | 0.183 | 0.167 | 0.000 | 0 |
| deveval | DeepSeek read-only agent | 0.375 | 0.268 | 1.000 | 0.263 | 8 |
| deveval | Agent-as-a-Judge | 0.562 | 0.569 | 0.667 | 0.444 | 3 |
| deveval | CodeVisionary | 0.438 | 0.400 | 0.396 | 0.000 | 0 |
| appworld | 0xReviewer | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| appworld | DeepSeek text-only | 0.292 | 0.255 | 0.688 | 0.509 | 19 |
| appworld | DeepSeek metadata | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| appworld | DeepSeek read-only agent | 0.771 | 0.753 | 1.000 | 0.686 | 1 |
| appworld | Agent-as-a-Judge | 0.625 | 0.680 | 0.667 | 0.400 | 2 |
| appworld | CodeVisionary | 0.479 | 0.469 | 0.479 | 0.000 | 0 |

所有方法使用相同 144 条输入和相同 deterministic gold。旧 v1 四方法预测未重跑、未修改；失败与 INC 均保留在无条件分母中。详细置信区间、逐 benchmark 混淆矩阵、provider token 及配对检验见 `COMPARISON.md` 和 `comparison.json`。
