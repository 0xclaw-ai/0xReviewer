# 外部 benchmark 实验摘要

本结果是 RepoExec、DevEval、AppWorld 的 CEM 适配测评，只覆盖“已给定原子依赖声明后的调用核验”，不把原任务功能通过/失败直接当作 CEM，也不覆盖 claim extraction 或仓库自动配置。

| 范围 | 方法 | 无条件准确率 | Macro-F1 | 非 INC 覆盖率 | CEM-F1 | False-CEM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| overall | 0xreviewer_atomic | 0.875 | 0.611 | 1.000 | 0.880 | 12 |
| overall | deepseek_text_only | 0.424 | 0.314 | 0.743 | 0.599 | 45 |
| overall | deepseek_metadata | 0.104 | 0.092 | 0.097 | 0.000 | 0 |
| overall | deepseek_readonly_agent | 0.639 | 0.436 | 1.000 | 0.574 | 10 |
| repoexec | 0xreviewer_atomic | 0.958 | 0.654 | 1.000 | 0.962 | 2 |
| repoexec | deepseek_text_only | 0.500 | 0.373 | 0.750 | 0.667 | 9 |
| repoexec | deepseek_metadata | 0.083 | 0.089 | 0.125 | 0.000 | 0 |
| repoexec | deepseek_readonly_agent | 0.771 | 0.523 | 1.000 | 0.762 | 1 |
| deveval | 0xreviewer_atomic | 0.667 | 0.505 | 1.000 | 0.704 | 10 |
| deveval | deepseek_text_only | 0.479 | 0.352 | 0.792 | 0.623 | 17 |
| deveval | deepseek_metadata | 0.229 | 0.183 | 0.167 | 0.000 | 0 |
| deveval | deepseek_readonly_agent | 0.375 | 0.268 | 1.000 | 0.263 | 8 |
| appworld | 0xreviewer_atomic | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| appworld | deepseek_text_only | 0.292 | 0.255 | 0.688 | 0.509 | 19 |
| appworld | deepseek_metadata | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| appworld | deepseek_readonly_agent | 0.771 | 0.753 | 1.000 | 0.686 | 1 |

DeepSeek 三个方法均为非权威 baseline；0xReviewer 的结论来自确定性代码证据。运行失败与 INC 全部保留在无条件分母中。详细置信区间、逐 benchmark 混淆矩阵及配对 McNemar 检验见 `COMPARISON.md` 和 `comparison.json`。
