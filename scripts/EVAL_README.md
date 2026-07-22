# 心脏 ECG 诊断模型 — 评估指南

## 需要带走的文件

1. **模型权重**：`checkpoints/final_ecg_model_contrastive.pt`（4.8MB）
2. **评估脚本**：`scripts/eval_standalone.py`（内含最优阈值）
3. **整个项目文件夹**：需要 `data/`, `models/`, `utils/` 模块

*注意：第 2、3 项在 scripts/ 和项目根目录下，建议把整个项目拷走。*

## 在你同学电脑上的运行步骤

### 1. 安装依赖

```bash
pip install torch torchvision numpy scikit-learn h5py
```

建议 Python 3.10+。

### 2. 数据

需要 `test_matched.h5` 文件（在 `/mnt/d/AI_Project/cardiac_ecg_diagnosis/data/` 同级的 mimic_data 目录下）。
如果位置不同，用 `--data_dir` 指定：

```bash
python scripts/eval_standalone.py \
    --checkpoint checkpoints/final_ecg_model_contrastive.pt \
    --data_dir /path/to/folder/containing/test_matched.h5
```

### 3. 运行评估

```bash
cd /path/to/cardiac_ecg_diagnosis  # 项目根目录
python scripts/eval_standalone.py
```

常用选项：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--checkpoint` | 模型路径 | `checkpoints/final_ecg_model_contrastive.pt` |
| `--data_dir` | test_matched.h5 所在目录 | 使用 config 中的路径 |
| `--split` | 数据集拆分 | `test`（可选 `val`, `train`） |
| `--batch_size` | 批大小 | `64` |
| `--device` | 设备 | 自动选 CUDA 或 CPU |
| `--save_report` | 保存 JSON 报告 | 不保存 |

GPU 可用时自动用 GPU，否则用 CPU。

### 4. 输出示例

脚本会打印三个部分：

```
═══ DEFAULT threshold = 0.5 ═══
所有类别 F1 = 0.0（正常的，不用慌）

═══ OPTIMIZED per-class thresholds ═══
Cardiomegaly      AUROC=0.7489  F1=0.3144
Effusion          AUROC=0.7904  F1=0.3211
...
Macro Average     AUROC=0.6846  F1=0.2084

═══ Threshold Summary ═══
各类别默认阈值 0.50 → 最优阈值的 F1 提升对比
```

---

## 最优阈值汇总

| 类别 | 阈值 | 测试集 F1 |
|------|------|-----------|
| 心影增大 (Cardiomegaly) | **0.15** | 0.314 |
| 胸腔积液 (Effusion) | **0.15** | 0.321 |
| 肺水肿 (Edema) | **0.50** | 0.000* |
| 肺不张 (Atelectasis) | **0.16** | 0.304 |
| 肺实变 (Consolidation) | **0.07** | 0.102 |
| **Macro 平均** | | **0.208** |

*\*Edema 在所有方法下均无法检测（F1=0），需要更多该类数据或不同策略。*

## 决策阈值在实际部署中的使用

在推理时，对每个类别的预测概率分别使用对应的阈值：

```python
thresholds = {"Cardiomegaly": 0.15, "Effusion": 0.15, "Edema": 0.50,
              "Atelectasis": 0.16, "Consolidation": 0.07}

# probs: [N, 5] sigmoid 输出
predictions = (probs >= [thresholds[c] for c in class_names]).astype(float)
```

---

有问题联系我。
