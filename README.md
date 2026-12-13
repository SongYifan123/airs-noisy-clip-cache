# 标签出错时，如何给 CLIP 的少样本示例分配权重？

**[在线阅读论文（PDF）](https://github.com/SongYifan123/airs-noisy-clip-cache/blob/main/paper/main.pdf)** · [下载论文](https://github.com/SongYifan123/airs-noisy-clip-cache/raw/refs/heads/main/paper/main.pdf) · [查看完整实验结果（CSV）](results/all_conditions.csv)

AIRS 课程项目 · *Class Mass and Label Noise in Training-Free CLIP Adaptation*

## 研究问题

给 CLIP 每类几张带标签的示例图，就可以让它参考相似图片来分类，无需重新训练模型。但如果一张狗的照片被标成了猫，它就可能给“猫”投错一票。

本项目以 [Tip-Adapter](https://github.com/gaopengcuhk/Tip-Adapter) 为基础，根据图片与标签的匹配程度降低可疑示例的权重。这样做也会削弱某些类别的总票数。我们想知道，**把每个类别的总权重恢复到加权前的水平，能否提高分类准确率？**

## 实验发现

在 CIFAR-10 上，每类提供 16 张示例图，分别随机改错 20%、40% 和 60% 的标签。将三个噪声水平的结果在每个随机种子内取平均后，按类别归一化比等权投票平均高 **0.31 个百分点**。5 个随机种子对应的 95% 置信区间为 −0.28 至 +0.89 个百分点，尚不能确认有稳定提升。

对照方法的选择也会影响结论。在 EuroSAT 的相同设置下，按类别归一化比全局归一化高 2.76 个百分点，却比等权投票低 0.12 个百分点。恢复类别总权重有时能缓解过度降权，也可能让错误标签重新获得更多票数。

[论文附录](paper/main.pdf)列出了全部 56 组实验条件，涵盖 CIFAR-10、CIFAR-100 和 EuroSAT，每类 4 或 16 张示例，以及随机错标和按文本相似度错标两种方式。[逐次实验记录](results/)包含所选参数和准确率，汇总表共 1,400 条记录。

## 复现方法

在仓库根目录运行以下命令。实验使用 Python 3.11 和 CPU，依赖版本见 [requirements.txt](requirements.txt)。

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/smoke.py
```

### 用现有结果生成图表

仓库已包含原始实验记录，无需下载模型或数据集。以下命令会重新生成论文中的示意图、实验图表和附录。编译 PDF 还需安装 Tectonic。

```sh
.venv/bin/python scripts/figure_schematic.py
.venv/bin/python scripts/report_results.py
tectonic -X compile paper/main.tex
```

### 从头运行 CIFAR-10 实验

```sh
.venv/bin/python scripts/bootstrap.py --upstream --weights --datasets cifar10
.venv/bin/python scripts/prepare_features.py --config configs/main.json --dataset cifar10
.venv/bin/python scripts/evaluate.py --config configs/main.json --dataset cifar10 --output tmp/cifar10.jsonl
```

将三条命令中的 `cifar10` 换成 `cifar100` 或 `eurosat` 即可运行其他数据集。主实验每类另用 8 张干净样本选择参数。复现 CIFAR-10 的小验证集实验时，在评估命令中增加 `--val-per-class 2`。每次评估请使用新的输出文件名，脚本会拒绝覆盖已有结果。

[核心算法](src/reliable_cache/methods.py) · [实验配置](configs/main.json) · [数据划分](results/splits/) · [论文源码](paper/main.tex)
