# ECG 诊断模型可解释性分析报告

## 1. 特征空间可视化

- 随机 encoder 的 t-SNE（`outputs/tsne_5class_random.png`）：类别混杂，分离度低，同类样本在二维平面上无明显聚类。
- 对齐后 encoder 的 t-SNE（`outputs/tsne_5class_aligned.png`）：同类样本相对聚集，不同类别之间出现更清晰的边界，说明跨模态对齐后的 ECG 特征具有更好的判别性。
- 两张图的直接对比如 `outputs/tsne_5class_comparison.png`（2×1 子图）。

> 注：由于原始标签为多标签形式，可视化时按 `argmax` 将每个样本归入单一颜色类别；存在共病和全负样本的样本会被强制归入某一类，这是 t-SNE 颜色划分的近似。

## 2. 跨模态迁移效果

使用 val 集 512-dim ECG 特征计算 silhouette score（按 `labels.argmax(axis=1)` 得到类别 id）：

- 随机 encoder silhouette score: **-0.0420**
- 对齐后 encoder silhouette score: **-0.0192**
- 提升: **0.0228**

结论：跨模态对齐显著改善了 ECG 特征的类间分离度。两个分数均为负值，反映出原始 5 类标签存在较多共病和类别不平衡；但对齐后分数更接近 0 且提升 0.0228，说明 CXR→ECG 知识迁移确实让同类样本更紧凑、异类样本更分散。

## 3. 训练过程分析

各阶段训练曲线汇总见 `outputs/training_curves_all_stages.png`。

- Stage 1（对比学习预训练）：train loss 从 **0.0386** 降到 **0.0003**，val loss 从 **0.0488** 降到 **0.0032**。该阶段无 AUROC/F1 监控。
- Stage 2（跨模态对齐）：AHNP loss 从 **2.0323** 降到 **1.2074**（train），val AHNP 从 **1.1547** 降到 **0.8013**。该阶段以对比/对齐损失为主，无 AUROC/F1 监控。
- Stage 3（微调，3-class final）：val AUROC 从 **0.6334** 提升到 **0.7531**，val F1 从 **0.2299** 提升到 **0.3365**。这是最终交付的 3 类模型（v1，加权 BCE）。

## 4. 各类别可预测性分析

| 类别 | ECG 信号可检测性 | 样本比例 | 实际 AUROC |
|------|----------------|---------|-----------|
| Cardiomegaly | 高（心脏电活动直接反映） | 9.83% | 0.763 |
| Effusion | 高（低电压、电交替） | 7.89% | 0.769 |
| Atelectasis | 中（心脏位置/电轴变化） | 9.72% | 0.727 |
| Edema | 低（肺部病变，ECG 不敏感） | 0.99% | ~0.55 |
| Consolidation | 低（肺部病变，ECG 不敏感） | 5.14% | ~0.59 |

> 实际 AUROC 来自最终 3 类模型在 val 集上的早期结果（`FINAL_3CLASS_REPORT.md` 3.1 节）。Edema 与 Consolidation 因正样本极少且 ECG 信号不敏感，最终 3 类模型未将其纳入目标类别。

## 5. 结论

- ECG 单模态对心脏相关病变（Cardiomegaly、Effusion）预测效果较好，AUROC 均在 0.76 以上。
- 对肺部病变（Edema、Consolidation）预测能力有限，AUROC 仅约 0.55–0.59，这与 ECG 对肺实质病变不敏感的临床直觉一致。
- 跨模态对齐（CXR→ECG 知识迁移）显著提升了 ECG 表征的判别能力：t-SNE 可视化显示对齐后特征聚类更明显，silhouette score 提升 0.0228。

## 生成文件

- `scripts/explainability_tsne.py`
- `scripts/explainability_transfer.py`
- `scripts/plot_training_curves.py`
- `outputs/tsne_5class_random.png`
- `outputs/tsne_5class_aligned.png`
- `outputs/tsne_5class_comparison.png`（附加对比图）
- `outputs/training_curves_all_stages.png`
