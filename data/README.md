# 论文数据的出处

Xi Wang、Shijia Xu、Rongfeng Guo，*The Cost of Compression: A Rate-Distortion Limit on Factual Hallucination*，Findings of IJCNLP-AACL 2026，第 4579–4598 页。[正式 PDF](https://aclanthology.org/2026.findings-aacl.232.pdf)

- `paper.csv` 按 [第 7 页表 2](https://aclanthology.org/2026.findings-aacl.232.pdf#page=7)和[第 17 页表 5–7](https://aclanthology.org/2026.findings-aacl.232.pdf#page=17)抄录参数和数值，保留原来的小数位。空格表示原表没有该项。表 2 与附录部分重复。N = 5,000，K = 10，码率用 bit/事实，错误率用 0 到 1 的比例。表 7 的条件错误率不含未见事实。
- `table16.csv` 只记录[第 20 页表 16](https://aclanthology.org/2026.findings-aacl.232.pdf#page=20)的原文均值、标准误和题量，供并列比较。所有本组结果均来自训练脚本。没有将作者的结果用作训练标签或调整目标。
- 论文正文式（3）、（5）、（6）与附录 A、B 说明率失真函数、覆盖与压缩的分解以及数值反演方法。大模型探针的配置见附录 C。

## 字段

| 字段 | 定义 |
|---|---|
| M、B、c | 观察到的独立事实数、答案存储预算（bit）、每条事实支持的题数 |
| rate、seen | 每条事实预算 B/M、已见事实的条件错误率下界 |
| coverage、selective | 仅未覆盖部分的错误贡献、只无损存储部分答案时的总错误率 |
| all、structured | 每题独立时的总错误率下界、按已知关系共享答案时的总错误率下界 |
| context、covered | 上下文类比的条件错误率、覆盖题数 cM |
| paper_independent、paper_shared | 原表 16 独立组和共享组的原题错误率均值，后缀 _se 表示标准误 |

## 合成数据

每组训练数据均由源码中的随机种子生成。主实验种子见 `src/facts.py`，独立复验种子为 5001 至 5040。训练没有使用语料、外部模型权重或个人信息。网页内置的三组标签由主实验的前三个种子生成。
