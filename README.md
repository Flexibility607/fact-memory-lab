# 事实记忆与模型参数量

[在线实验室](https://flexibility607.cn/fact-memory/) · [实验报告与推导](https://flexibility607.cn/fact-memory/report/) · [离线实验](https://flexibility607.cn/fact-memory/offline.html) · [数据与复验记录](validation/README.md)

在同一批问答题上，改变同一个对象在不同问法下的编号，网络需要多少参数才能答对 95% 的原题？如果把模型规模固定下来，换一种问法还能答对多少？这里存放信息论课程第七组的实验代码和计算记录。全部网络使用合成数据训练，可以在 CPU 上运行。

## 从哪里开始

- **课堂演示**。访问[现场训练](https://flexibility607.cn/fact-memory/#live)，点击课堂示例。训练结束后，只交换测试问法 3 和 6 的编号规则，观察同一网络的正确率变化。解压仓库后直接打开 [site/index.html](site/index.html) 也可以断网训练。
- **核对论文数据**。安装 Python 3.12，在仓库根目录运行 `python reproduce.py paper --out rebuilt/paper`。此步骤只用标准库。检查输出的 `reproduction.csv`，89 个数值的 `matches` 均应为 1。
- **查阅课程报告的结果**。直接查看[参数量与门槛](results/thresholds.csv)、[各组统计量](results/summary.csv)及[对照实验](validation/)。主实验取 20 个随机种子，图上的均值和置信区间来自逐次实验记录。

## 代码与实验的对应关系

| 报告内容 | 程序入口 | 输入和结果 |
|---|---|---|
| 二元信源、手写数字、异或 | [课程计算检查](course/check_report.py) | [课堂图表记录](course/README.md)。手写数字和异或任务仅保留汇总曲线，不能逐次还原原训练 |
| 论文表 2、5、6、7 | [率失真函数与数值求逆](src/theory.py) | [原表摘录](data/paper.csv)和[逐项比较](results/reproduction.csv) |
| 20 字节编码 | [Python 编码与解码](src/finite_code.py)、[浏览器实现](web/codec.js) | 比较保留前 48 个答案与分组向量量化，[400 对结果](validation/codec_trials.csv)及[均值和区间](validation/codec_summary.csv) |
| 独立事实与共享事实 | [题量扫描](src/load_sweep.py) | [论文表 16](data/table16.csv)与[本组逐次结果](results/load.csv)。使用相同题量和分组方式，网络规模、输入形式不同 |
| 确定编号规则 | [问答构造](src/facts.py)、[条件熵估计](src/identify.py) | 仅用训练题选择系数，[五种划分、20 个种子的结果](results/identify.csv) |
| 固定事实与重复次数的训练 | [MLP 与小型 Transformer](src/train.py)、[配对汇总](src/analyze.py) | [MLP 记录](results/mlp.csv)、[Transformer 记录](results/att.csv)、[逐种子配对差](results/paired.csv) |
| 更换测试时的编号规则 | [交换测试](tests/shift_control.py) | 保持权重不变，[20 个种子的原始计数](validation/template_shift.csv) |
| 浏览器训练及结果展示 | [训练线程](web/live.js)、[控制与导出](web/session.js)、[打包程序](src/build_web.py) | [网页数据](results/web-data.json)与[课堂示例导出](validation/browser_example.csv) |

### 如何读主实验结果

三组使用相同的 128 条独立事实、训练题、初始权重和训练步数。每条事实用 8 个模板训练，另外 2 个模板测试。将训练步数固定为 500，在实测的 31 档隐藏层宽度中查找原题平均正确率首次达到 95% 的规模。

| 实体编号 | 首次达标的参数量 | 固定为 2,218 个参数时，新问法的平均正确率 |
|---|---:|---:|
| 原始编号 | 1,482 | 14.36% |
| 规则对齐 | 263 | 100.00% |
| 错误规则 | 1,436 | 11.70% |

对齐时从 128 个候选规则中选取一个，网络外另存 7 bit 系数。上述参数量只计网络权重和偏置。固定 2,218 个参数并仅交换两个测试模板的地址规则，对齐组在 20 个种子上的平均正确率降至 9.30%。这些结果适用于本实验的合成任务和训练条件。

![不同模型规模下，三种编号的原题测试正确率](figures/04-recall.svg)

## 运行方法

参考环境为 Python 3.12.7、NumPy 1.26.4、PyTorch 2.5.1 CPU。推荐使用虚拟环境。在 Windows PowerShell 中执行下列命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests/test_lab.py
.\.venv\Scripts\python.exe course/check_report.py
.\.venv\Scripts\python.exe reproduce.py smoke --jobs 2 --out rebuilt/smoke
.\.venv\Scripts\python.exe reproduce.py audit --out rebuilt/audit
.\.venv\Scripts\python.exe reproduce.py controls --jobs 3 --out rebuilt/controls
.\.venv\Scripts\python.exe reproduce.py all --jobs 5 --out rebuilt/full
```

Linux 和 macOS 将解释器路径换为 `.venv/bin/python`。多进程数可降至 1。各命令可独立运行，请为新实验另选输出目录，保留 `results/` 和 `validation/` 的原始记录。

| 命令 | 运行内容 |
|---|---|
| `smoke` | 用种子 3407、宽度 16 与 96 训练三种编号的网络，对照保存的六组计数 |
| `audit` | 从已有记录重新估计规则、计算配对统计并生成网页，不重新训练 |
| `controls` | 运行 400 对 20 字节编码，单独重训 20 个网络并交换测试模板的编号规则 |
| `all` | 完整重训 4,284 次并汇总。包含题量对照 24 次、主扫描 1,860 次、小型 Transformer 360 次、轮换模板 480 次和新种子复验 1,560 次 |
| `web` | 用现有记录生成可独立打开的网页。命令为 `python reproduce.py web --out rebuilt/web` |

运行 `python verify_files.py` 校验随仓库提供的文件。不同平台上的浮点数值可能有细小差异，重训后请核对每个种子的计数。已安装 Node.js 的环境还可以运行 `python tests/check_live.py` 和 `python tests/check_codec.py`，分别比较两种语言实现的训练和编码结果。

## 网页部署

[博客资料页](https://flexibility607.cn/resources/)收录了信息论实验室。博客使用 Astro 在构建时将实验界面、图表和计算逻辑放入站点模板，提供[论文复现](https://flexibility607.cn/fact-memory/#theory)、[题量对照](https://flexibility607.cn/fact-memory/#load)、[等熵实验](https://flexibility607.cn/fact-memory/#encoding)和[现场训练](https://flexibility607.cn/fact-memory/#live)四个入口。浏览器下载静态页面后，在本机的 Web Worker 中训练小型网络。课堂示例选用种子 3407、宽度 96、训练 500 步，换规则后的 28/256 即 10.94% 是单次结果。

仓库提供可独立托管的网页和生成程序。把 `rebuilt/web/index.html` 放到支持 UTF-8 的静态站点即可使用，浏览器需允许 JavaScript 和 Blob Worker。博客的导航与主题由站点工程提供。页面内嵌的 ECharts 和 Lucide 图标保留了[第三方许可与声明](web/vendor/)。

## 文献与复现范围

[Wang、Xu 和 Guo 的论文](https://aclanthology.org/2026.findings-aacl.232.pdf)给出了事实记忆中的率失真下界。我们按论文参数复算表 2、5、6 和 7 的数值，使用小型网络比较表 16 的分组趋势，未重新微调论文中的大语言模型。20 字节实际编码、编号规则估计与交换测试为本组的扩展实验。参见[原始数据说明](data/README.md)、[复验记录](validation/README.md)和[各图数据来源](figures/README.md)。
