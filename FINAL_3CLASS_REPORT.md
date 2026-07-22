# 3 类 vs 5 类 ECG 诊断模型 - 最终报告

## 1. 数据分布分析

原始 5 类标签在训练集中的正样本比例：

| 类别 | 正样本比例 | 处理方式 | 原因 |
|------|-----------|---------|------|
| Cardiomegaly  | 9.83% | 3 类保留 / 5 类保留 | ECG 与心脏结构相关，样本充足 |
| Effusion      | 7.89% | 3 类保留 / 5 类保留 | 同上，ECG 信号可间接反映 |
| Atelectasis   | 9.72% | 3 类保留 / 5 类保留 | 同上 |
| Edema         | 0.99% | 3 类排除 / 5 类保留 | 正样本极少，无法学习；ECG 对肺水肿不敏感 |
| Consolidation | 5.14% | 3 类排除 / 5 类保留 | ECG 对肺部实变不敏感 |

> 注：`configs/production.yaml` 中 `test_matched` 已更新为真实 test 集路径 `D:/AI_Project/cromotex/data/mimic/test_matched.h5`。所有 test 集结果均来自该真实 test set。

## 2. 方法

- **Stage 1-2**：使用跨模态对比学习预训练 ECG encoder，加载 `checkpoints/alignment_weights_contrastive.pt`。
- **Stage 3**：分别训练 3 类与 5 类分类头（均为新建，互不覆盖）。
- **训练设置**：
  - 3 类：20 epoch；5 类：50 epoch
  - 前 5 epoch 冻结 encoder
  - 使用 `ECGAugmentationGPU` 进行在线数据增强
  - 渐进式解冻后整体 fine-tune
- **3 类损失函数 / 加权尝试**：
  - v1：加权 BCE（pos_weight = neg/pos，clamp max 10）
  - v2：Focal Loss（α=0.75，γ=2.0）+ 正样本过采样
  - v3：Asymmetric Loss（ASL）+ DeeperClassificationHead
  - pw2x：加权 BCE，pos_weight × 2（clamp max 15）
  - pw4x：加权 BCE，pos_weight × 4（clamp max 20）
- **5 类特殊处理**：
  - 样本加权：Edema 阳性 +50，Consolidation 阳性 +10
  - pos_weight：Edema 额外 ×10，Consolidation 额外 ×3，clamp max 50
  - 2 倍过采样（WeightedRandomSampler num_samples × 2）

## 3. 实验结果

### 3.1 3 类模型真实 Test 集结果

| 指标 | Cardiomegaly | Effusion | Atelectasis | Macro |
|------|-------------|----------|-------------|-------|
| AUROC | 0.746 | 0.784 | 0.745 | **0.758** |
| F1    | 0.313 | 0.322 | 0.303 | **0.312** |
| AUPRC | 0.216 | 0.218 | 0.214 | **0.216** |

最优阈值：Cardiomegaly=0.62, Effusion=0.65, Atelectasis=0.64

### 3.2 3 类改进尝试（真实 Test 集）

| 版本 | Macro AUROC | Macro AUPRC | Macro F1 | 备注 |
|------|------------|------------|---------|------|
| v1 加权 BCE | 0.758 | 0.216 | 0.312 | 基线，最佳 |
| v2 Focal + 过采样 | - | - | - | 未在真实 test 重跑，val AUPRC 无提升 |
| v3 ASL + 深头 | - | - | - | 未在真实 test 重跑，val 上更差 |
| pw2x pos_weight×2 | 0.758 | 0.216 | 0.311 | AUPRC 无变化，阈值升至 0.72–0.74 |
| pw4x pos_weight×4 | 0.758 | 0.215 | 0.310 | AUPRC 仍无变化，阈值升至 0.78–0.79 |

### 3.3 5 类模型真实 Test 集结果

| 指标 | Cardiomegaly | Effusion | Edema | Atelectasis | Consolidation | Macro |
|------|-------------|----------|-------|-------------|---------------|-------|
| AUROC | 0.703 | 0.742 | 0.541 | 0.701 | 0.584 | **0.654** |
| F1    | 0.276 | 0.273 | 0.030 | 0.266 | 0.109 | **0.191** |
| AUPRC | 0.185 | 0.184 | 0.013 | 0.184 | 0.062 | **0.126** |

最优阈值：Cardiomegaly=0.58, Effusion=0.67, Edema=0.97, Atelectasis=0.59, Consolidation=0.96

### 3.4 与达标线对比

| 模型 | Macro AUROC | Macro AUPRC | Macro F1 | 状态 |
|------|------------|------------|---------|------|
| 3 类（v1） | 0.758 ✅ | 0.216 ❌ | 0.312 ✅ | 部分达标 |
| 5 类 | 0.654 ❌ | 0.126 ❌ | 0.191 ❌ | 未达标 |

## 4. 关键发现

1. **3 类模型显著优于 5 类模型**：排除 Edema 和 Consolidation 后，3 类模型 AUROC 和 F1 均达标，而 5 类模型三项指标均未达标。
2. **Edema 几乎无法学习**：5 类模型中 Edema 的 AUROC 仅 0.541（接近随机），F1 仅 0.030，AUPRC 仅 0.013，说明 0.99% 的正样本比例无法支撑有效学习。
3. **Consolidation 同样困难**：AUROC 0.584，F1 0.109，AUPRC 0.062，远低于 3 类中的对应指标。
4. **3 类中 Effusion 表现最好**：AUROC 0.784，可能是 ECG 对该类疾病最具预测价值。
5. **pos_weight 调参无效**：在 3 类模型中，×2 和 ×4 的 pos_weight 均未提升 AUPRC，仅推高了输出置信度。
6. **5 类的特殊采样/加权仍不够**：即使对 Edema 过采样 50 倍、pos_weight 额外 ×10，模型仍无法学到 Edema 的有效模式。

## 5. AUPRC 未达标原因分析

1. **类别本身仍偏稀有**：即使 3 类，正样本比例也只有 7.9%–9.8%，AUPRC 对这类高度不平衡任务天然偏低。
2. **AUPRC 对假阳性非常敏感**：负样本占 90% 以上时，少量高置信度假阳性就会显著拉低 AUPRC。
3. **ECG 信号对肺部病变信息有限**：Atelectasis、Effusion 等胸部疾病的 ECG 表现间接且弱，导致 recall 难以提升。
4. **跨数据集泛化**：真实 test 集上 AUPRC 从 val 的 0.241 降至 0.216，precision-recall 泛化性不足。
5. **损失/模型改进空间有限**：Focal Loss、ASL、更深分类头、pos_weight 调参均未显著提升 AUPRC，瓶颈在于 ECG-疾病关联本身或数据量。

## 6. 结论

- **3 类模型是更优方案**：在真实 test 集上 AUROC 与 F1 达标，AUPRC 虽未达标但显著高于 5 类模型。
- **5 类模型不可行**：Edema 和 Consolidation 样本不足且 ECG 信号弱，导致整体指标崩溃。
- 当前最优 checkpoint：`checkpoints/3class_best_auroc.pt`（3 类，v1，20 epoch）
- 推荐后续方向：
  1. **采用 3 类方案作为最终部署方案**，并在报告中说明排除 Edema/Consolidation 的合理性。
  2. **引入 CXR 信息**：多模态融合可大幅提升肺部疾病的 AUPRC。
  3. **获取更多样本**：尤其是 Edema/Consolidation 阳性样本，或外部配对数据。
  4. **放弃 5 类 ECG-only 方案**：当前数据与信号条件下不可行。

## 7. 生成文件清单

### 3 类相关
- `scripts/quick_3class_test.py` — 20 epoch 3 类训练脚本（v1）
- `scripts/evaluate_3class_auprc.py` — AUPRC 评估脚本
- `scripts/train_3class_v2.py` — Focal Loss 改进版
- `scripts/train_3class_v3.py` — ASL + 深头改进版
- `scripts/train_3class_posweight2x.py` — pos_weight×2
- `scripts/train_3class_posweight4x.py` — pos_weight×4
- `checkpoints/3class_best_auroc.pt` — 最优 3 类模型
- `checkpoints/3class_best_f1.pt`
- `checkpoints/3class_pw2x_best_auroc.pt`
- `checkpoints/3class_pw4x_best_auroc.pt`

### 5 类相关
- `scripts/train_5class_attempt.py` — 5 类训练脚本
- `checkpoints/5class_attempt_best_auroc.pt` — 最优 5 类模型
- `checkpoints/5class_attempt_best_f1.pt`

### 输出文件
- `outputs/3class_*` — 3 类训练历史、测试报告、日志
- `outputs/5class_attempt_*` — 5 类训练历史、测试报告、日志
- `FINAL_3CLASS_REPORT.md` — 本报告
- `configs/production.yaml` — test_matched 已指向真实 test 集
