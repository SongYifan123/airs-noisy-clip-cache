# 文献核对范围

2026-11-29，ARIS `research-lit`，sources: web，composed into project research records。

Coverage receipt: 6 个固定 paper IDs，6 个已提取，0 个失败/遗漏。只使用已检索的官方出版社、会议论文或作者代码证据。提取者 `/root/aris_literature_extract` 只读取冻结的 core.json；完成的是指定片段的机制提取，不是完整论文审计或穷尽式新颖性检索。

## 与本项目直接相关的边界

- CLIP（ICML 2021）：提供预训练图文表示与零样本分类，归功于原作者。
- Tip-Adapter（ECCV 2022）：提供冻结视觉特征、one-hot 标签缓存、指数相似度检索及与 CLIP logits 融合的基础机制。本文单次确定性裁剪与原代码增强缓存有差异，必须披露。
- NtUA（BMVC 2024）：已使用置信度为 CLIP 缓存加权；不能把“置信度加权缓存”当作本项目的新发明。本项目研究有噪观测标签的静态缓存，以及恢复观测类别总量这一小操作。
- TraNFS（CVPR 2022）：有噪小样本支持集已经是正式研究问题；其学习式聚合、训练与数据协议不同，不能直接抄录原论文数字来排名。
- Prompt-tuning robustness（ICCV 2023）：讨论类名与预训练表示对噪声鲁棒性的作用，研究对象包含可学习提示；本文固定提示和骨干。
- TDA（CVPR 2024）：使用动态测试伪标签的正负缓存，无需反向传播；与固定监督支持缓存协议不同。

原始证据位于 `.aris/verify-papers/research-lit-evidence/core.json`；论文引用的作者、题名、年份与会议已再次核对。提取时待补齐的 CLIP/TDA 完整作者名单已通过 PMLR/CVF 第一页核对并写入 bibliography。

研究缺口的安全表述：这是观察类别质量分配的受控经验研究，没有建立“首次提出类别归一化”的优先权。实际性能结论只能来自正式测量，不能从文献标题或探索结果推断。
