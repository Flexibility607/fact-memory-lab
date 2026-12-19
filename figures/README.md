# 图表与图注

以下图表来自实验页的 Apache ECharts 矢量导出功能，尺寸 1120 × 570。建议课堂上优先用图 04 和 05。每张图可用 Chrome 或 Edge 单独打开，文字与线条可随缩放保持清晰。

| 文件 | 对应读法 |
|---|---|
| [01-coverage.svg](01-coverage.svg) | 固定 $B=160$ bit。每题独立与每条事实支持 10 题的总错误率下界。虚线标出 $M=250$ |
| [02-rate-distortion.svg](02-rate-distortion.svg) | 等概十元信源的率失真函数。标记点对应 0.64 bit/事实和 53.15% 条件错误率下界 |
| [03-query-load.svg](03-query-load.svg) | 表 16 原文均值与本组小网络结果。横轴为四个离散题量，纵轴是原题错误率。模型和输入类型不同 |
| [04-recall.svg](04-recall.svg) | 单隐藏层 MLP 对训练原题的平均正确率。目标为 95%，500 步，20 个种子，31 个宽度。横轴采用对数刻度 |
| [05-new-forms.svg](05-new-forms.svg) | 同一批事实只换问法。原始编号、对齐、错误规则在 2,218 个参数时分别为 14.36%、100%、11.70% |
| [06-new-facts.svg](06-new-facts.svg) | 换为新的随机答案，三条曲线均接近 10% |
| [07-single-run.svg](07-single-run.svg) | 浏览器课堂示例。两组网络固定宽度 96、种子 3407，观察 500 步内留出模板正确率 |
| [08-rule-change.svg](08-rule-change.svg) | 与图 07 完全相同的网络。在评估时交换模板 3 和 6 的地址偏移，保持模板标记不变 |

前两张来自原文公式与参数。第 03 张的论文数据和本组训练值分列，详见[论文出处](../data/README.md)。第 04 至 06 张的逐点区间见 `results/summary.csv`。第 07、08 张为单次运行，对应 `validation/browser_example.csv`，不能代替多种子的均值。
