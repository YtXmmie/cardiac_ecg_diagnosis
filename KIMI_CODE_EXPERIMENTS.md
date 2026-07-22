# Kimi Code 实验补跑提示词集

> 使用说明：将以下每个批次的提示词完整复制到 Kimi Code 的聊天框中，AI 会自动在 VS Code 中执行实验。
> 每批实验预计耗时已标注。建议按批次顺序执行。
> 所有实验基于项目：`D:/AI_Project/cardiac_ecg_diagnosis`

---

## 批次 1：不同随机种子（⭐ 最优先，约 40 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行以下两个 Stage 3 微调实验，使用不同的随机种子。

实验 1：seed=123，3 类完整路径微调
- 使用配置：configs/stage3_finetune_v3.yaml（或 configs/default.yaml）
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 123 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name seed123_3class
- 注意：如果 configs/stage3_finetune_v3.yaml 不存在，请复制 configs/default.yaml 并修改 num_classes=3 和 class_names

实验 2：seed=2024，3 类完整路径微调
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 2024 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name seed2024_3class

执行完成后，请告诉我：
1. 每个实验最终的 val_AUROC 和 val_F1（或 test_AUROC / test_F1）
2. 输出文件路径（如 outputs/seed123_3class_history.json 或类似文件）
3. 最佳检查点路径

如果 Stage 1/2 的检查点不存在，脚本可能会自动从头训练。请观察训练日志，如果 Stage 1 开始训练，说明需要更长时间，请告诉我当前进度。
```

---

## 批次 2：损失函数消融 — 3 类（⭐ 优先，约 60 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 3 类任务的损失函数消融实验。

背景：当前 3 类完整路径使用加权 BCE（positive_sample_weight），需要在 3 类上对比不同损失函数的效果。

实验 1：标准 BCE（无加权）
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name loss_bce_unweighted_3class --finetune_loss bce
- 注意：同时需要确保配置中 positive_sample_weight = 1.0（无加权），请检查 configs/stage3_finetune_v3.yaml 中的 positive_sample_weight 字段，如果不是 1.0，请临时修改配置文件或命令行覆盖

实验 2：Focal Loss (γ=1)
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name loss_focal_gamma1_3class --finetune_loss focal
- 注意：需要在配置中将 focal_gamma 设为 1.0

实验 3：Focal Loss (γ=2) 
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name loss_focal_gamma2_3class --finetune_loss focal
- 注意：配置中 focal_gamma 保持 2.0（默认值）

实验 4：ASL Loss（如果支持）
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name loss_asl_3class --finetune_loss asl

执行完成后，请告诉我每个实验的：
1. 最终 val_AUROC 和 val_F1（或 Test 集结果）
2. 输出文件路径
3. 训练历史 JSON 文件路径
```

---

## 批次 3：学习率敏感性 — Stage 3，3 类（约 80 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 3 类 Stage 3 微调的学习率敏感性实验。

背景：当前默认学习率配置为 Phase 1 (冻结编码器): lr=1e-4，Phase 2 (解冻): lr=1e-5。需要在 3 类上测试不同学习率。

请先检查 configs/stage3_finetune_v3.yaml（或 default.yaml）中的 finetune_lr 字段，了解当前学习率配置方式。

实验设计（每个实验只改学习率，其他保持一致）：

实验 1：lr = 1e-3
- 请临时修改配置文件中的 finetune_lr 为 1.0e-3，然后运行：
  python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name lr_1e-3_3class

实验 2：lr = 5e-4
- 修改 finetune_lr 为 5.0e-4，运行同上，--experiment_name lr_5e-4_3class

实验 3：lr = 5e-5
- 修改 finetune_lr 为 5.0e-5，运行同上，--experiment_name lr_5e-5_3class

实验 4：lr = 1e-5
- 修改 finetune_lr 为 1.0e-5，运行同上，--experiment_name lr_1e-5_3class

如果配置文件使用两阶段学习率（Phase 1 和 Phase 2 不同），请保持 Phase 1 的学习率不变，只修改 Phase 2 的学习率，或者统一使用同一个学习率并在报告中说明。

执行完成后请告诉我：
1. 每个学习率下的最终 val_AUROC 和 val_F1
2. 输出文件路径
3. 是否存在学习率过高导致训练不稳定（如 loss NaN）的情况
```

---

## 批次 4：Batch Size 敏感性 — Stage 3，3 类（约 60 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 3 类 Stage 3 微调的 Batch Size 敏感性实验。

背景：当前默认 batch_size=32。需要测试 16 和 64。

实验 1：Batch Size = 16
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name bs16_3class --batch_size 16

实验 2：Batch Size = 64
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name bs64_3class --batch_size 64

执行完成后请告诉我：
1. 每个 batch size 下的最终 val_AUROC 和 val_F1
2. 每 epoch 的训练时间
3. 输出文件路径
4. 是否存在内存不足（OOM）的情况
```

---

## 批次 5：微调策略消融 — 3 类（约 50 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 3 类微调的微调策略消融实验。

背景：当前使用渐进解冻策略（Phase 1 冻结编码器只训练分类头，Phase 2 解冻编码器）。需要对比全冻结和全微调。

请先查看 trainers/ 目录下的 finetune 相关代码（如 finetune_v3.py 或包含 train_finetune_v3 函数的文件），了解如何实现"全冻结"和"全微调"策略。

实验 1：全冻结（仅训练分类头，不解冻编码器）
- 这通常对应于只运行 Phase 1（没有 Phase 2 解冻阶段）
- 请检查训练代码中是否有参数控制是否进行渐进解冻，或者是否可以通过设置 finetune_epochs 只运行 Phase 1 的 epoch 数来实现
- 如果没有现成参数，请修改训练代码或配置文件来实现"只冻结编码器训练"
- 命令参考：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name freeze_only_3class

实验 2：全微调（从头解冻全部编码器）
- 这通常对应于从第 1 个 epoch 就解冻编码器（没有 Phase 1 冻结阶段）
- 类似地，请检查代码如何实现
- 命令参考：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name full_unfreeze_3class

如果代码中不支持直接切换微调策略，请告诉我代码结构，我指导你如何修改。

执行完成后请告诉我：
1. 全冻结策略的最终 val_AUROC 和 val_F1
2. 全微调策略的最终 val_AUROC 和 val_F1
3. 与渐进解冻（本研究默认，AUROC=0.7531, F1=0.3365）的对比
```

---

## 批次 6：预训练策略消融 — 3 类（⚠️ 较慢，约 3-6 小时）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 3 类任务的预训练策略消融实验。

背景：当前完整路径是 对比学习(Stage1a) + MAE(Stage1b) + CXR监督(Stage1c) + 跨模态对齐(Stage2) + 微调(Stage3)。
需要对比：仅对比学习、仅 MAE、对比+MAE（无 CXR 对齐）三种配置。

已有检查点（请确认存在）：
- checkpoints/ecg_encoder_contrastive.pt — 仅对比学习预训练
- checkpoints/ecg_encoder_mae.pt — 仅 MAE 预训练
- checkpoints/alignment_weights_contrastive.pt — 对比学习+对齐

实验 1：仅对比学习（Stage 1a）→ 直接微调（跳过 Stage 1b/1c/2）
- 需要使用 --skip_alignment 参数跳过对齐阶段
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name pretrain_only_contrastive_3class --skip_alignment

实验 2：仅 MAE（Stage 1b）→ 直接微调（跳过 Stage 1a/1c/2）
- 命令：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy mae --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name pretrain_only_mae_3class --skip_alignment

实验 3：对比学习 + MAE（无 CXR 对齐）→ 微调
- 这个需要先运行 Stage 1a（对比学习），然后 Stage 1b（MAE），然后 Stage 3（微调），跳过 Stage 1c 和 Stage 2
- 或者使用已有的检查点组合
- 命令参考：python train.py --config configs/stage3_finetune_v3.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name pretrain_contrastive_mae_noalign_3class --skip_alignment

注意：这些实验可能需要先检查已有检查点是否能正确加载。如果检查点不存在或不匹配，可能需要从头训练 Stage 1，这会非常耗时（数小时）。

执行完成后请告诉我：
1. 每个配置的最终 Test AUROC 和 F1
2. 是否成功加载了预训练检查点
3. 如果需要从头训练，告诉我当前进度
```

---

## 批次 7：温度系数 τ 敏感性 — Stage 2（⚠️ 慢，约 2-4 小时）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 Stage 2 跨模态对齐的温度系数 τ 敏感性实验。

背景：当前默认 τ=0.07。需要测试 τ=0.05, 0.1, 0.2。

实验设计：
1. 复制 configs/default.yaml 为新的配置文件（如 configs/tau_sweep.yaml）
2. 修改 prototype_loss 部分中的 temperature 字段
3. 运行 Stage 2 对齐 + Stage 3 微调

实验 1：τ = 0.05
- 修改配置 temperature: 0.05
- 命令：python train.py --config configs/tau_sweep.yaml --stage align --ecg_strategy contrastive --seed 42
- 然后：python train.py --config configs/tau_sweep.yaml --stage finetune_v3 --ecg_strategy contrastive --seed 42 --class_indices 0 1 3 --class_names Cardiomegaly Effusion Atelectasis --num_classes 3 --experiment_name tau005

实验 2：τ = 0.1
- temperature: 0.1
- 同上流程

实验 3：τ = 0.2
- temperature: 0.2
- 同上流程

注意：每个 τ 值都需要重新跑 Stage 2（对齐），这很耗时。如果时间有限，优先只做 τ=0.05 和 τ=0.1。

执行完成后请告诉我每个 τ 值下的：
1. Stage 2 最终 val_total 损失
2. Stage 3 最终 val_AUROC 和 val_F1
```

---

## 批次 8：掩码比例敏感性 — Stage 1b（⚠️ 慢，约 4-8 小时）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 Stage 1b MAE 预训练的掩码比例敏感性实验。

背景：当前默认 mask_ratio=0.75。需要测试 mask_ratio=0.50 和 0.90。

实验设计：
1. 复制 configs/default.yaml 为 configs/mask_sweep.yaml
2. 修改 mae 部分中的 mask_ratio 字段
3. 运行 Stage 1b MAE 预训练

实验 1：掩码比例 = 50%
- 修改 mask_ratio: 0.50
- 命令：python train.py --config configs/mask_sweep.yaml --stage pretrain --ecg_strategy mae --seed 42
- 记录最终 val_loss

实验 2：掩码比例 = 90%
- 修改 mask_ratio: 0.90
- 同上命令

注意：Stage 1b 预训练每个实验需要约 2-4 小时。如果时间有限，可以只做一个（如 50%）。

执行完成后请告诉我：
1. 每个掩码比例下的最终 val_loss
2. 训练是否稳定
```

---

## 批次 9：错误分析 — 测试集假阳性/假阴性样本提取（⭐ 优先，约 15 分钟）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中修改代码，以保存测试集每个样本的预测结果，用于错误分析。

背景：论文需要分析测试集（4,464 例）上的假阳性（预测概率>阈值，但真实标签=0）和假阴性（预测概率<阈值，但真实标签=1）样本。当前 evaluate.py 只输出聚合指标，不保存个体样本结果。

请执行以下步骤：

步骤 1：修改 evaluate.py 或创建一个新的脚本 save_predictions.py
- 加载最佳 3 类检查点：checkpoints/3class_best_auroc.pt
- 对 test_matched 数据集进行推理
- 保存每个样本的以下信息到 CSV 文件：
  - subject_id（如果 h5 文件中有）或样本索引
  - 真实标签（3 类：[Cardiomegaly, Effusion, Atelectasis]）
  - 预测概率（3 类）
  - 预测标签（使用最佳阈值：[0.64, 0.65, 0.62]）

步骤 2：创建错误分析脚本
- 从 CSV 中提取每个类别的假阳性和假阴性样本
- 统计每个类别的假阳性数量和假阴性数量
- 计算假阳性/假阴性样本的预测概率分布

步骤 3：如果 test_matched.h5 中有 patient demographics 数据（如年龄、性别等），请一并提取并统计错误样本的元数据分布

请告诉我：
1. 每个类别的假阳性数量和假阴性数量
2. 假阳性/假阴性的平均预测概率
3. 是否能提取年龄、性别等元数据（如果能，请统计错误样本 vs 正确样本的分布差异）
4. 生成的 CSV 文件路径

如果 h5 文件中没有 subject_id 或 demographics 数据，请告诉我 h5 文件的 key 列表，我会指导你如何分析。
```

---

## 批次 10：对齐损失组合消融 — Stage 2（⚠️ 极慢，约 6-10 小时）

**提示词（直接复制到 Kimi Code）：**

```
请在本项目目录 D:/AI_Project/cardiac_ecg_diagnosis 中执行 Stage 2 跨模态对齐的对齐损失组合消融实验。

背景：当前使用 AHNP + Prototype 组合损失。需要单独测试 InfoNCE、AHNP、Prototype 三种损失。

实验设计（需要修改 trainers/alignment.py 或相关文件）：

实验 1：仅 InfoNCE
- 需要修改对齐训练代码，只使用 InfoNCE 损失
- 如果没有现成的参数控制，可能需要临时修改代码

实验 2：仅 AHNP
- 只使用 AHNP 损失

实验 3：仅 Prototype
- 只使用 Prototype 损失

每个实验需要：
1. 运行 Stage 2 对齐（约 30-60 分钟）
2. 运行 Stage 3 微调（约 20-30 分钟）
3. 记录 Stage 2 最终 val_total 和 Stage 3 最终 Test AUROC/F1

注意：这组实验最耗时，建议放在最后做。如果代码修改复杂，请告诉我对齐训练代码的结构，我指导你如何修改。
```

---

## 汇总检查清单

所有实验跑完后，请确认以下文件是否已生成：

| 实验 | 期望输出文件（在 outputs/ 目录下） |
|------|-----------------------------------|
| seed=123 | seed123_3class_history.json |
| seed=2024 | seed2024_3class_history.json |
| 损失函数-BCE | loss_bce_unweighted_3class_history.json |
| 损失函数-Focalγ1 | loss_focal_gamma1_3class_history.json |
| 损失函数-Focalγ2 | loss_focal_gamma2_3class_history.json |
| 学习率 1e-3 | lr_1e-3_3class_history.json |
| 学习率 5e-4 | lr_5e-4_3class_history.json |
| 学习率 5e-5 | lr_5e-5_3class_history.json |
| 学习率 1e-5 | lr_1e-5_3class_history.json |
| Batch Size 16 | bs16_3class_history.json |
| Batch Size 64 | bs64_3class_history.json |
| 全冻结 | freeze_only_3class_history.json |
| 全微调 | full_unfreeze_3class_history.json |
| 仅对比学习 | pretrain_only_contrastive_3class_history.json |
| 仅 MAE | pretrain_only_mae_3class_history.json |
| τ=0.05 | tau005_history.json |
| τ=0.1 | tau01_history.json |
| 掩码 50% | mask50_history.json |
| 掩码 90% | mask90_history.json |
| 错误分析 | test_predictions_3class.csv |

---

> ⚠️ 时间有限时的优先级建议：
> 1. 批次 1（随机种子）— 40 分钟，论文刚需
> 2. 批次 2（损失函数）— 60 分钟，论文刚需
> 3. 批次 9（错误分析）— 15 分钟，论文刚需
> 4. 批次 3（学习率）— 80 分钟，补充材料
> 5. 批次 4（Batch Size）— 60 分钟，补充材料
> 6. 其他批次按需执行
