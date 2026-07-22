# 心脏疾病教师网络辅助的 ECG 单模态诊断

本项目基于《参考文献代码设计指导报告》实现，目标是在训练阶段利用配对的 **CXR + ECG** 多模态数据构建教师网络，并通过跨模态对齐将知识迁移到仅使用 **ECG** 的学生网络，最终完成心脏疾病多标签诊断。

## 两种必须对比的预训练策略

1. **策略 1：基于对比学习的自监督预训练**（参考 CroMoTEX）
2. **策略 2：基于随机掩码重建的自监督预训练**（参考 ECCL）

## 项目结构

```
cardiac_ecg_diagnosis/
├── configs/
│   ├── production.yaml           # 锁定配置：用于最终训练（同学机器使用）
│   ├── default.yaml              # 默认配置
│   ├── quick_test.yaml           # 快速测试
│   └── demo.yaml / demo_mae.yaml # 演示配置
├── data/                         # 数据加载与增强
├── models/                       # 编码器、MAE、投影头、分类头
├── losses/                       # 损失函数
├── trainers/                     # 三阶段训练器
├── explainability/               # 可解释性分析
├── utils/                        # 工具函数（种子、早停、学习率调度）
├── scripts/
│   ├── verify_environment.py     # 环境校验
│   ├── compare_and_report.py     # 策略对比报告
│   ├── run_strategy1.ps1         # 策略 1 一键运行
│   ├── run_strategy2.ps1         # 策略 2 一键运行
│   └── compare_strategies.ps1    # 对比评估
├── train.py                      # 主训练入口
├── evaluate.py                   # 评估脚本（支持 --report）
├── demo_app.py                   # Streamlit 演示
├── AI_CONSTRAINTS.md             # 同学端 AI 行为约束
├── HANDOFF.md                    # 交接清单
├── README_FOR_PARTNER.md         # 同学操作指南
└── requirements.txt              # 精确锁定的依赖版本
```

## 环境安装

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 数据说明

数据位于 `D:/MIMIC`，包含以下 H5 文件：

| 文件 | 内容 | 尺寸 |
|---|---|---|
| `pretrain_ecg_train.h5` | 仅 ECG（自监督预训练） | `(573126, 12, 1000)` |
| `pretrain_ecg_val.h5` | 仅 ECG | `(142983, 12, 1000)` |
| `train_matched.h5` | ECG + CXR + labels | ECG `(44628, 12, 1000)`，CXR `(44628, 3, 224, 224)`，labels `(44628, 5)` |
| `val_matched.h5` | ECG + CXR + labels | 6656 条 |
| `test_matched.h5` | ECG + CXR + labels | 12712 条 |

> 注：原始报告中假设 3 类标签，但实际 H5 数据包含 5 类。配置文件已自动适配为 5 类。

## 快速开始

项目已预装依赖到 `.venv/`，并在 `checkpoints/` 中保留了一个使用 `configs/quick_test.yaml`（64 样本、1 epoch、CPU）跑出的策略 1 示例权重，可用于直接验证 `evaluate.py`。

### 0. 快速验证（无需训练）

```powershell
.\.venv\Scripts\activate
python evaluate.py --config configs/quick_test.yaml --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test --device cpu
```

### 1. 数据探查

```powershell
python inspect_data.py --data_dir D:/MIMIC
```

### 2. 运行策略 1（对比学习）

```powershell
python train.py --config configs/default.yaml --ecg_strategy contrastive --stage all
```

或：

```powershell
.\run_strategy1.ps1
```

### 3. 运行策略 2（MAE 掩码重建）

```powershell
python train.py --config configs/default.yaml --ecg_strategy mae --stage all
```

或：

```powershell
.\run_strategy2.ps1
```

### 4. 评估与对比

```powershell
# 评估策略 1
python evaluate.py --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test

# 评估策略 2
python evaluate.py --checkpoint checkpoints/final_ecg_model_mae.pt --split test

# 或一键对比
.\compare_strategies.ps1
```

### 5. 可解释性可视化

```powershell
python evaluate.py --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test --tsne
```

可视化结果保存在 `outputs/` 目录。

## 三阶段训练流程

1. **阶段 1a/1b**：ECG 自监督预训练（对比学习 或 MAE）。
2. **阶段 1c**：CXR 监督预训练（教师网络），训练完成后冻结。
3. **阶段 2**：跨模态对齐，使用 AHNP 监督对比损失 + 原型对比损失。
4. **阶段 3**：丢弃 CXR 分支，仅微调 ECG 学生网络。

## 配置调整

编辑 `configs/default.yaml` 可调整：

- 数据路径与键名
- 模型维度（`feature_dim`、`embed_dim` 等）
- 训练 epoch、学习率、batch size
- 是否限制样本数（`num_samples`，用于快速测试）

## 最终训练（同学机器）

最终训练必须使用锁定的 `configs/production.yaml`，确保结果可复现：

```powershell
python scripts/verify_environment.py --config configs/production.yaml
python train.py --config configs/production.yaml --ecg_strategy contrastive --stage all --seed 42
python train.py --config configs/production.yaml --ecg_strategy mae --stage all --seed 42
python scripts/compare_strategies.ps1
```

详见 `README_FOR_PARTNER.md` 和 `HANDOFF.md`。

## 结果一致性与 AI 约束

- 所有训练阶段默认启用确定性模式（`deterministic: true`），固定随机种子。
- `requirements.txt` 精确锁定依赖版本。
- 同学电脑上的 AI **不得修改**模型结构、损失函数、训练流程、超参数和输出文件命名。
- 完整约束见 `AI_CONSTRAINTS.md`。

## 注意事项

- 默认使用 CUDA，如不可用则自动回退到 CPU。
- 训练完整模型需要较大显存，生产配置面向 16GB+ GPU。
- 如 H5 键名与默认不同，请在配置文件中修改 `ecg_key`、`cxr_key`、`label_key`。
- 如需生成结构化评估报告，运行 `evaluate.py` 时加上 `--report`。
