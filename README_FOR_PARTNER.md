# 同学操作指南

> 你只需要做三件事：配环境、跑训练、返回结果。代码已经改好，不要改代码。

---

## 第一步：准备环境

1. 把项目放到你电脑的 `D:\project\cardiac_ecg_diagnosis`（或其他路径）。
2. 确认数据在 `D:\MIMIC` 下，包含以下文件：
   - `pretrain_ecg_train.h5`
   - `pretrain_ecg_val.h5`
   - `train_matched_rechunked.h5`
   - `val_matched_rechunked.h5`
   - `test_matched_rechunked.h5`
3. 打开 PowerShell，进入项目目录：

```powershell
cd D:\project\cardiac_ecg_diagnosis
```

4. 创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

5. 安装依赖：

```powershell
pip install -r requirements.txt
```

如果 `torch` 安装后不是 CUDA 版本，再运行：

```powershell
pip install torch==2.12.1+cu126 torchvision==0.27.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

---

## 第二步：校验环境

```powershell
.\.venv\Scripts\activate
python scripts/verify_environment.py --config configs/production.yaml --output environment_check.json
```

看到 `Environment check passed.` 才能继续。如果失败，检查：
- 依赖版本是否和 `requirements.txt` 一致
- H5 文件路径是否正确

---

## 第三步：运行训练

### 方式 A：逐条命令（推荐，便于观察）

```powershell
# 策略 1：对比学习
python train.py --config configs/production.yaml --ecg_strategy contrastive --stage all --seed 42

# 策略 2：MAE
python train.py --config configs/production.yaml --ecg_strategy mae --stage all --seed 42
```

### 方式 B：一键脚本

```powershell
.\scripts\run_strategy1.ps1
.\scripts\run_strategy2.ps1
```

> 注意：训练时间较长，请确保电脑不会休眠。可以在 PowerShell 用 `Tee-Object` 保存日志：
> ```powershell
> python train.py --config configs/production.yaml --ecg_strategy contrastive --stage all --seed 42 | Tee-Object strategy1.log
> ```

---

## 第四步：生成评估报告

训练完成后，运行：

```powershell
.\scripts\compare_strategies.ps1
```

这会生成：
- `outputs/eval_report_test_contrastive.json`
- `outputs/eval_report_test_mae.json`
- `outputs/comparison_report_test.json`
- `outputs/comparison_summary_test.txt`
- `outputs/tsne_test_contrastive.png`
- `outputs/tsne_test_mae.png`

---

## 第五步：判断效果好不好

打开 `outputs/comparison_summary_test.txt`，看类似下面的内容：

```text
CONTRASTIVE:
  Macro AUROC: 0.7234
  Macro AUPRC: 0.3612
  Macro F1:    0.3123
  Pass:        YES

MAE:
  Macro AUROC: 0.7156
  Macro AUPRC: 0.3521
  Macro F1:    0.3056
  Pass:        YES

Winner by macro AUROC: CONTRASTIVE
Both strategies pass criteria: YES
```

**好的标准**：
- 两种策略的 `Pass` 都是 `YES`
- `Both strategies pass criteria` 是 `YES`
- 两种策略的 `Macro AUROC` 都 ≥ 0.70

如果没有达标，请把 `outputs/` 下的所有文件和训练日志一起发回来，不要自己改参数重跑。

---

## 第六步：返回结果

把以下文件打包发给代码作者：

```
checkpoints/ 下的所有 .pt 文件 + config_used.yaml
outputs/ 下的所有文件
environment_check.json
strategy1.log（如果有）
strategy2.log（如果有）
```

打包命令：

```powershell
Compress-Archive -Path "D:\project\cardiac_ecg_diagnosis" -DestinationPath "cardiac_ecg_results.zip"
```

---

## 重要提醒

1. **不要改代码**，尤其是 `models/`、`losses/`、`trainers/`、`data/`、`utils/` 里的文件。
2. **不要改 `configs/production.yaml`** 里的任何数字，只能改数据路径。
3. **不要删输出文件**，也不要重命名。
4. 遇到问题先问代码作者，不要让你电脑上的 AI 自动优化或提速。

更多约束见 `AI_CONSTRAINTS.md`，完整交接说明见 `HANDOFF.md`。
