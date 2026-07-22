# AI 行为约束文档（必读）

> 本文档用于约束在同学电脑上运行的 AI 助手（包括任何自动代码补全、优化、提速工具）。
> 核心原则：**结果一致性高于一切**。
> 任何提速、优化、美化代码的行为，都不得改变最终生成的模型权重、评估指标和可视化结果。

---

## 1. 项目背景与分工

- **代码修改方**：你同学本地 AI 之前的代码已被本仓库作者统一修改完成。
- **训练执行方**：同学负责在他电脑上配置环境并运行训练。
- **展示使用方**：本仓库作者使用同学返回的模型文件和报告制作展示网页。

因此，同学电脑上 AI 的**唯一合法角色**是：
1. 帮助安装依赖、修复环境报错；
2. 帮助解释代码和日志；
3. 帮助按本文档运行脚本；
4. 记录训练过程。

**不允许**同学电脑上的 AI 对代码进行任何可能影响训练结果或输出文件结构的修改。

---

## 2. 绝对禁止修改的内容

以下文件、目录、参数、数值和流程，**未经明确书面授权，不得修改**。

### 2.1 源码文件（禁止修改）

- `models/` 下的所有文件（编码器、MAE、投影头、分类头结构）
- `losses/` 下的所有文件（损失函数实现）
- `trainers/` 下的所有文件（三阶段训练逻辑）
- `data/` 下的所有文件（数据集、采样器、增强）
- `explainability/` 下的所有文件（可视化、分离度计算）
- `inference/` 下的所有文件（推理封装）
- `utils/` 下的所有文件（配置加载、种子、训练工具）
- `train.py`、`evaluate.py`、`demo_app.py`

### 2.2 配置文件（禁止修改）

- `configs/production.yaml`：**这是最终训练唯一允许使用的配置**。任何数值都不可改。
- `configs/default.yaml`、`configs/demo.yaml`、`configs/quick_test.yaml`：仅用于本地测试，不得用于最终训练。

`production.yaml` 中被锁定的关键字段包括但不限于：

```yaml
seed: 42
deterministic: true
use_warmup: true
warmup_epochs: 5
gradient_clip: 1.0
use_amp: false
batch_size: 32
num_workers: 4

ecg_contrastive_epochs: 40
mae_epochs: 40
cxr_pretrain_epochs: 40
alignment_epochs: 40
finetune_epochs: 50

ecg_pretrain_lr: 1.0e-3
mae_lr: 1.5e-4
cxr_pretrain_lr: 1.0e-4
alignment_lr: 1.0e-4
finetune_lr: 5.0e-5

early_stopping:
  patience: 7
  min_delta: 1.0e-4

pass_criteria:
  min_macro_auroc: 0.70
  min_macro_auprc: 0.35
  min_macro_f1: 0.30
```

### 2.3 训练流程（禁止修改）

- 必须使用 `python train.py --config configs/production.yaml --ecg_strategy {contrastive|mae} --stage all --seed 42`
- 必须先运行 `python scripts/verify_environment.py --config configs/production.yaml --output environment_check.json`
- 不得跳过任何 stage，不得修改 stage 顺序。
- 不得使用 `--skip_cxr` 以外的额外参数。

### 2.4 输出文件（禁止修改）

训练完成后，以下文件必须存在且命名**完全一致**：

```
checkpoints/
  ├── config_used.yaml
  ├── ecg_encoder_contrastive.pt
  ├── ecg_encoder_mae.pt
  ├── ecg_mae.pt
  ├── cxr_teacher_pretrained.pt
  ├── alignment_weights_contrastive.pt
  ├── alignment_weights_mae.pt
  ├── final_ecg_model_contrastive.pt
  └── final_ecg_model_mae.pt

outputs/
  ├── stage1a_contrastive_history.json
  ├── stage1b_mae_history.json
  ├── stage1c_cxr_history.json
  ├── stage2_alignment_contrastive_history.json
  ├── stage2_alignment_mae_history.json
  ├── stage3_finetune_contrastive_history.json
  ├── stage3_finetune_mae_history.json
  ├── eval_report_test_contrastive.json
  ├── eval_report_test_mae.json
  ├── comparison_report_test.json
  ├── comparison_summary_test.txt
  ├── tsne_test_contrastive.png
  └── tsne_test_mae.png

environment_check.json
```

**禁止**重命名、删除、合并这些文件。**禁止**让 AI 自动把输出移到其他目录。

---

## 3. 允许 AI 做的事情

以下行为不会影响结果一致性，可以进行：

1. **安装依赖**：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
   如果 torch/torchvision 安装失败，可按 `requirements.txt` 中的注释从 CUDA wheel index 安装。

2. **修复路径问题**：如果同学的数据盘不是 `D:/MIMIC`，仅允许修改 `configs/production.yaml` 中的**数据路径**，不允许改其他任何字段。

3. **解释报错**：帮助理解 CUDA OOM、文件不存在、依赖缺失等错误。

4. **运行验证脚本**：
   ```powershell
   python scripts/verify_environment.py --config configs/production.yaml
   python tests/test_modules.py
   python tests/test_pipeline.py
   ```

5. **查看日志和报告**：解释 `outputs/` 下的 JSON/txt 文件含义。

---

## 4. 常见陷阱（必须避免）

### 陷阱 1："我帮你优化一下训练速度"

**禁止的提速手段**：
- 修改 `torch.backends.cudnn.benchmark = True`
- 替换 AdamW 为其他优化器
- 增大/减小学习率
- 修改 batch size
- 使用混合精度（`use_amp` 已经是 false，不要打开）
- 删除 EarlyStopping 或修改 patience
- 减少 epoch 数量

这些都会改变结果。

### 陷阱 2："这个损失函数可以改得更好"

**禁止的行为**：
- 修改 `AHNPSupervisedCMA` 的 beta、temperature
- 修改原型损失的权重（当前固定 0.2）
- 添加新的损失项
- 修改损失函数实现

### 陷阱 3："模型结构可以轻量化"

**禁止的行为**：
- 减小 embed_dim、depth、num_heads
- 改 patch_size
- 换 Backbone
- 改 feature_dim

### 陷阱 4："输出文件我帮你整理一下"

**禁止的行为**：
- 重命名模型文件
- 删除中间 checkpoint
- 把报告移到其他目录
- 修改报告中的数字

---

## 5. 结果一致性 checklist

同学电脑上 AI 每次建议修改前，必须逐条确认：

- [ ] 修改的是否是环境/路径类问题？
- [ ] 修改的是否在 `models/`、`losses/`、`trainers/`、`data/`、`utils/`、`configs/production.yaml` 之外？
- [ ] 修改是否会影响 `seed`、`deterministic`、`batch_size`、学习率、epoch、模型维度？
- [ ] 修改是否会改变输出文件命名或结构？
- [ ] 如果以上任何一条为“是”，则**不允许修改**，应仅记录问题并反馈给代码作者。

---

## 6. 违规修改的后果

如果同学电脑上的 AI 违反了以上任何一条，导致：
- 模型文件结构不一致
- 评估指标与作者本地预期不同
- 输出文件缺失或命名错误

则该次训练结果**无效**，必须重新训练。

---

*本文档与 `HANDOFF.md`、`README_FOR_PARTNER.md` 配套使用。*
