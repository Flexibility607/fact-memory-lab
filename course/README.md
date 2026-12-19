# 课程报告的数据与计算

运行 `python course/check_report.py` 核对报告中使用的熵率、测试准确率、条件熵、原题正确率及新问法的对照结果。需要 Python 和 NumPy。计算时读取当前目录的 [data](data/)、根目录的 [results](../results/) 及 [validation](../validation/)，不会启动网络训练。

| 记录 | 读法 |
|---|---|
| [二元信源](data/markov.csv) | 51 档翻转概率对应的熵率和均匀预测的交叉熵 |
| [手写数字](data/digits.csv) | 用相同的图片判断奇偶、辨认数字，比较 7 档宽度下的平均测试准确率 |
| [异或](data/xor.csv) | 读取首位、前三位异或和十位异或的准确率 |
| [闭卷问答](data/t5.csv) | [Roberts 等原文表 1](https://aclanthology.org/2020.emnlp-main.437.pdf#page=4)中四个 T5 模型的数据 |
| [地址统计](data/address_diagnostics.csv) | 按 20 个种子逐个计算答案的经验条件熵及只用地址预测时可达到的最高训练正确率 |

前四个文件取自小组展示时的图表。手写数字和异或任务仅留存汇总值，缺少各次初始化、完整的数据划分和优化设置，能检查曲线及公式，不能据此逐次重训出这些点。地址统计由独立生成的问答数据算出。其余训练记录及编码结果见[复验说明](../validation/README.md)。
