# 项目交接文档

> 本仓库已完成代码更新。同学只需按本文档配置环境、运行训练、返回结果文件。
> **不要修改代码，不要修改 `configs/production.yaml`，不要修改输出文件命名。**

---

## 1. 本次代码更新的核心变化

为提升训练效果稳定性和结果可判别性，本次更新做了以下增强：

1. **确定性训练**：默认关闭 `cudnn.benchmark`，统一随机种子，所有 DataLoader worker 使用固定种子。
2. **学习率 warmup + cosine**：每个训练阶段都使用线性 warmup + 余弦退火。
3. **Early Stopping**：Stage 1/2/3 均加入早停，保存验证集上表现最好的模型。
4. **验证集监控**：Stage 1/2/3 每个 epoch 结束后都评估验证损失/指标。
5. **训练历史记录**：每个阶段保存 JSON 格式的训练曲线到 `outputs/`。
6. **结构化评估报告**：`evaluate.py --report` 生成 `eval_report_test_*.json`，包含 AUROC/AUPRC/F1/Accuracy、类分离度、pass/fail 判定。
7. **策略对比脚本**：`scripts/compare_and_report.py` 一键对比两种策略并输出 winner。
8. **环境校验脚本**：`scripts/verify_environment.py` 检查依赖版本和数据路径。
9. **依赖版本锁定**：`requirements.txt` 精确到具体版本，避免不同机器结果不同。
10. **生产配置锁定**：`configs/production.yaml` 用于最终训练，所有参数写死。

---

## 2. 同学需要返回的文件清单

训练完成后，请将以下文件打包返回给代码作者：

### 2.1 模型权重（必须）

```
checkpoints/
  ├── config_used.yaml                  # 实际使用的配置快照
  ├── ecg_encoder_contrastive.pt        # Stage 1a 对比学习编码器
  ├── ecg_encoder_mae.pt                # Stage 1b MAE 编码器
  ├── ecg_mae.pt                        # 完整 MAE 模型（策略2）
  ├── cxr_teacher_pretrained.pt         # CXR 教师网络
  ├── alignment_weights_contrastive.pt  # Stage 2 对齐权重（策略1）
  ├── alignment_weights_mae.pt          # Stage 2 对齐权重（策略2）
  ├── final_ecg_model_contrastive.pt    # 最终 ECG 模型（策略1）
  └── final_ecg_model_mae.pt            # 最终 ECG 模型（策略2）
```

### 2.2 训练历史与日志（必须）

```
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
```

### 2.3 环境校验（必须）

```
environment_check.json
```

### 2.4 训练终端日志（建议）

如果方便，请同时保存训练时的终端输出：

```powershell
python scripts/run_strategy1.ps1 | Tee-Object strategy1.log
python scripts/run_strategy2.ps1 | Tee-Object strategy2.log
```

---

## 3. 训练运行命令

### 3.1 环境准备

```powershell
# 1. 进入项目目录
cd D:\project\cardiac_ecg_diagnosis

# 2. 创建虚拟环境
python -m venv .venv

# 3. 激活环境
.\.venv\Scripts\activate

# 4. 安装依赖
pip install -r requirements.txt

# 如果 torch/torchvision 安装后不是 CUDA 版本，运行：
# pip install torch==2.12.1+cu126 torchvision==0.27.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

### 3.2 校验环境与数据

```powershell
.\.venv\Scripts\activate
python scripts/verify_environment.py --config configs/production.yaml --output environment_check.json
```

如果这一步失败，请检查：
- Python 版本是否为 3.13.x
- `requirements.txt` 中的包版本是否安装正确
- `D:/MIMIC` 下的 H5 文件是否存在

### 3.3 运行训练

```powershell
# 策略 1：对比学习
.\.venv\Scripts\activate
python train.py --config configs/production.yaml --ecg_strategy contrastive --stage all --seed 42

# 策略 2：MAE
python train.py --config configs/production.yaml --ecg_strategy mae --stage all --seed 42
```

或者使用一键脚本：

```powershell
.\scripts\run_strategy1.ps1
.\scripts\run_strategy2.ps1
```

### 3.4 生成评估报告

```powershell
# 策略 1
python evaluate.py --config configs/production.yaml --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test --report --tsne

# 策略 2
python evaluate.py --config configs/production.yaml --checkpoint checkpoints/final_ecg_model_mae.pt --split test --report --tsne

# 对比两种策略
python scripts/compare_and_report.py --output_dir outputs --split test

# 或者一键对比
.\scripts\compare_strategies.ps1
```

---

## 4. 效果达标标准

打开 `outputs/eval_report_test_contrastive.json` 和 `outputs/eval_report_test_mae.json`，查看 `pass_result` 字段：

```json
"pass_result": {
  "min_macro_auroc": { "value": 0.72, "threshold": 0.70, "passed": true },
  "min_macro_auprc": { "value": 0.36, "threshold": 0.35, "passed": true },
  "min_macro_f1":    { "value": 0.31, "threshold": 0.30, "passed": true },
  "overall_pass": true
}
```

**达标条件**：
- `overall_pass` 为 `true`
- 两种策略的 `macro AUROC` 都 ≥ 0.70
- `comparison_report_test.json` 中 `both_pass` 为 `true`

如果未达标：
1. 先确认训练是否完整跑完（没有 OOM 中断）。
2. 确认使用的是 `configs/production.yaml`，没有改参数。
3. 如果仍不达标，将 `outputs/` 下所有文件和终端日志返回给代码作者，由作者判断是否调整配置。

---

## 5. 打包方式

请将整个项目目录压缩（或仅返回必须文件）：

```powershell
# 方式 1：返回整个项目（推荐，便于排查）
Compress-Archive -Path "D:\project\cardiac_ecg_diagnosis" -DestinationPath "cardiac_ecg_results.zip"

# 方式 2：仅返回必须文件
$files = @(
    "checkpoints/config_used.yaml",
    "checkpoints/ecg_encoder_contrastive.pt",
    "checkpoints/ecg_encoder_mae.pt",
    "checkpoints/ecg_mae.pt",
    "checkpoints/cxr_teacher_pretrained.pt",
    "checkpoints/alignment_weights_contrastive.pt",
    "checkpoints/alignment_weights_mae.pt",
    "checkpoints/final_ecg_model_contrastive.pt",
    "checkpoints/final_ecg_model_mae.pt",
    "outputs/*",
    "environment_check.json"
)
Compress-Archive -Path $files -DestinationPath "cardiac_ecg_results.zip"
```

---

## 6. 同学端 AI 行为约束

同学电脑上的 AI **必须遵守** `AI_CONSTRAINTS.md` 中的规定。核心摘要：

- **禁止**修改 `models/`、`losses/`、`trainers/`、`data/`、`utils/` 源码。
- **禁止**修改 `configs/production.yaml` 中的任何训练参数。
- **禁止**修改输出文件命名或结构。
- **禁止**使用任何“提速”手段改变学习率、batch size、epoch、模型结构、随机种子。
- **允许**安装依赖、修复路径、解释代码、运行验证脚本。

---

## 7. 常见问题

### Q1: CUDA out of memory 怎么办？

首先确认 GPU 显存是否 ≥ 16GB。如果不足，请反馈给代码作者，**不要自行减小 batch_size 或模型维度**。如果必须调整，需由作者统一修改 `production.yaml` 并重新交接。

### Q2: 训练时间太长，能否减少 epoch？

**不能**。`production.yaml` 中的 epoch 数已锁定。如果训练时间过长，请记录每个阶段的耗时并反馈给作者。

### Q3: 评估指标比预期低很多（如 AUROC < 0.6）？

请确认：
1. 是否使用了 `configs/production.yaml`。
2. 是否完整跑完了所有 stage，没有中断。
3. 数据路径是否正确，H5 文件是否为 rechunked 版本。
4. 如果都确认无误，将 `outputs/`、`logs/`、`environment_check.json` 返回给作者。

### Q4: 可以修改数据路径吗？

可以，但只能修改 `configs/production.yaml` 中的以下字段：

```yaml
data_dir
pretrain_ecg_train
pretrain_ecg_val
pretrain_ecg_train_shards
train_matched
val_matched
test_matched
```

其他字段一律不能改。

---

*本文档与 `AI_CONSTRAINTS.md`、`README_FOR_PARTNER.md` 配套使用。*
