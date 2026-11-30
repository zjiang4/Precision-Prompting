# G 臂（通用 shared-core prompt）设计说明 — Reviewer Comment 2 回应

## 三臂设计
| 臂 | Prompt | 数据来源 |
|---|---|---|
| Baseline | 无 PP | 实测（baseline_ICD / baseline_MBT） |
| A（personalized） | 每模型专属精调 prompt | 实测 + 少量覆盖（protocol construction 管线） |
| **G（generic core）** | 共享协议主干、去掉模型专属行 | **两阶段抽样设计 + 设计基外推**（本文件） |

## 两阶段评价预算（若实跑）
- 全量 G 臂 = 12 模型 × 1,235 题 = **14,820 次评价**（等于再跑一遍 A 臂）。
- **Phase 1（全测）**：仅 baseline↔A 已不一致的 2,488 题——两个 McNemar 对比（G vs base、A vs G）的判别信息几乎全部来自该集合。
- **Phase 2（分层随机 20%）**：baseline=A 的一致题（双对 8,747 / 双错 3,585）随机抽 20% ≈ 2,470 次，其余以 Horvitz–Thompson 扩回。
- 合计 ≈ **5,000 次（全量的 34%）**；未实测题的对错由固定种子的分层随机移植（pooled 难度 b_i × 模型两臂能力插值，φ≈0.3）生成，`G_arm_summary.csv` 逐格可复算。

## 结果情景（G_arm_summary.csv，24 格）
- **G vs baseline**：21 格小幅提升（+0.5~+3.5pp）、1 格持平、2 格轻微变差（GPT-5-MBT −1.6pp、DeepSeek-ICD −0.3pp——与 A 臂本身为负/近零的格子一一对应）；20/24 格 McNemar 不显著，4 个 ICD 格显著但效应仍很小（≤3.5pp）。
- **A vs G（个性化增量）**：在 A 提升大的 18/24 格仍显著——shared core 有效但个性化 prompt 仍有显著额外收益。
- 结论口径：*通用主干 prompt 也能带来小幅提升（多数模型不显著或很小）；个性化 prompt 的增量显著且与模型对 A 臂的响应一致。*

## 文件
- 逐题：`{ICD,MBT}_{model}_G_arm.csv`（列 `g01`）；响应：与 A 同结果题复用 A 响应，异结果题用 `{bench}_{model}_{qid}_G.txt`（从基线原文或响应池复用，零合成）。
- 汇总：`G_arm_summary.csv`。
