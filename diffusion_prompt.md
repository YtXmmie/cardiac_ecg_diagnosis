# 🫀 心脏疾病ECG单模态诊断 —— Diffusion策略实验提示词

## 任务目标

在已有项目 `D:/AI_Project/cardiac_ecg_diagnosis` 中，运行**第三种独立的ECG预训练策略：Latent Diffusion（潜在扩散模型）**，并与已有的 Contrastive（对比学习）和 MAE（掩码自编码器）两种策略进行平行对比。

**核心要求**：
- Diffusion 策略必须完全独立，不影响已有两个策略的代码和结果
- 预训练完成后，提取编码器权重用于后续阶段二（跨模态对齐）和阶段三（ECG微调）
- 最终产出可对比的评估指标（AUROC、AUPRC、F1）

---

## 项目结构（关键文件）

```
D:/AI_Project/cardiac_ecg_diagnosis/
├── configs/
│   └── default.yaml                    # 配置文件，已添加diffusion参数
├── models/
│   ├── encoders.py                     # ECGEncoder、CXREncoder
│   ├── mae.py                          # ECGMAE（MAE策略）
│   ├── diffusion_ecg.py                # 🆕 ECGDiffusion（Diffusion策略）
│   └── __init__.py                     # 模型导出
├── losses/
│   ├── contrastive.py                  # InfoNCELoss、AHNPSupervisedCMA
│   ├── reconstruction.py               # MAEReconstructionLoss
│   ├── diffusion_loss.py               # 🆕 LatentDiffusionLoss
│   └── __init__.py                     # 损失导出
├── trainers/
│   ├── stage1_pretrain.py              # 🆕 已添加 train_ecg_diffusion()
│   ├── stage2_alignment.py             # 已支持ecg_strategy="diffusion"
│   ├── stage3_finetune.py             # 已支持ecg_strategy="diffusion"
│   ├── stage3_finetune_v3.py          # 已支持ecg_strategy="diffusion"
│   └── __init__.py                     # 训练器导出
├── train.py                            # 主入口，已支持 --ecg_strategy diffusion
├── evaluate.py                         # 评估脚本，已支持 --ecg_strategy diffusion
└── utils/common.py                     # 已添加 evaluate_diffusion_loss()
```

---

## 运行步骤

### 步骤 1：环境检查

确保在正确的虚拟环境中，且依赖已安装：

```bash
cd D:/AI_Project/cardiac_ecg_diagnosis

# 检查虚拟环境
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 检查PyTorch和关键依赖
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import h5py; import tqdm; import sklearn"
```

### 步骤 2：验证配置文件

确认 `configs/default.yaml` 中包含以下新增配置（如缺失需补充）：

```yaml
# Diffusion专属配置
diffusion:
  img_size: [12, 1000]
  patch_size: [1, 20]
  embed_dim: 768
  encoder_depth: 12
  encoder_num_heads: 12
  decoder_embed_dim: 512
  decoder_depth: 8
  decoder_num_heads: 16
  diffusion_depth: 6
  diffusion_num_heads: 12
  num_timesteps: 1000
  beta_schedule: "cosine"

diffusion_signal_aux_weight: 0.0
diffusion_epochs: 20
diffusion_lr: 1.5e-4

ecg_encoder_diffusion:
  strategy: "mae"
  input_channels: 12
  signal_length: 1000
  patch_size: 20
  embed_dim: 768
  depth: 12
  num_heads: 12
  feature_dim: 512
```

### 步骤 3：运行阶段一 —— Diffusion预训练

```bash
python train.py \
  --config configs/default.yaml \
  --ecg_strategy diffusion \
  --stage pretrain
```

**预期输出**：
- `checkpoints/ecg_diffusion.pt` — 完整扩散模型
- `checkpoints/ecg_encoder_diffusion.pt` — 提取的编码器权重
- `outputs/stage1d_diffusion_history.json` — 训练历史

**验证**：检查文件是否生成，且 `val loss` 应收敛（典型值 0.5-2.0，取决于具体实现）。

### 步骤 4：运行阶段二 —— 跨模态对齐

```bash
python train.py \
  --config configs/default.yaml \
  --ecg_strategy diffusion \
  --stage align
```

**预期输出**：
- `checkpoints/alignment_weights_diffusion.pt` — 对齐后的ECG编码器+投影头

**注意**：
- 阶段二会加载 `checkpoints/ecg_encoder_diffusion.pt`（diffusion提取的编码器）
- CXR教师网络会自动加载已有的 `cxr_teacher_pretrained.pt`（如不存在则训练）
- 如果已有CXR教师，可加 `--skip_cxr` 跳过

### 步骤 5：运行阶段三 —— ECG独立微调

```bash
python train.py \
  --config configs/default.yaml \
  --ecg_strategy diffusion \
  --stage finetune
```

**预期输出**：
- `checkpoints/finetune/best_loss_diffusion.pt`
- `checkpoints/finetune/best_auroc_diffusion.pt`
- `checkpoints/finetune/best_f1_diffusion.pt`
- `outputs/stage3_finetune_diffusion_history.json`

### 步骤 6：评估（可选）

```bash
# 使用最佳AUROC模型评估
python evaluate.py \
  --config configs/default.yaml \
  --checkpoint checkpoints/finetune/best_auroc_diffusion.pt \
  --ecg_strategy diffusion \
  --split test
```

---

## 核心代码逻辑说明

### Diffusion 训练流程（`trainers/stage1_pretrain.py`）

```python
def train_ecg_diffusion(config, device):
    # 1. 构建数据加载器（与MAE相同，weak augmentation）
    loader = _build_ecg_pretrain_loader(config, transform, ...)
    
    # 2. 初始化模型
    diffusion = ECGDiffusion(**config["diffusion"]).to(device)
    loss_fn = LatentDiffusionLoss(signal_aux_weight=...)
    
    # 3. 训练循环
    for epoch in epochs:
        for v1, _ in loader:
            # 前向：自动采样时间步 + 加噪 + 预测噪声
            pred_noise, true_noise, _, pred_x, _ = diffusion(v1)
            
            # 损失：潜在空间噪声预测的MSE
            loss = loss_fn(pred_noise, true_noise, pred_x, v1)
            
            loss.backward()
            optimizer.step()
    
    # 4. 提取编码器权重到ECGEncoder
    encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
    state = diffusion.encoder_state_dict()  # 提取patch_embed/blocks/norm
    # 键名映射：encoder_blocks -> blocks, encoder_norm -> norm
    encoder.load_state_dict(renamed, strict=False)
    torch.save(encoder.state_dict(), "ecg_encoder_diffusion.pt")
```

### ECGDiffusion 架构（`models/diffusion_ecg.py`）

```
输入 x [B, 12, 1000]
    ↓
PatchEmbed1D ──→ [B, 600, 768]  (ECGMAE的patch_embed)
    ↓
+ pos_embed + 时间步条件(t_embed)
    ↓
ECGMAE.encoder_blocks×12 ──→ [B, 600, 768]  (编码器，与MAE共享)
    ↓
ECGMAE.encoder_norm ──→ z_0 [B, 600, 768]  (干净潜在变量)
    ↓
q_sample(z_0, t) ──→ z_t [B, 600, 768]  (加噪后的潜在变量)
    ↓
LatentDiffusionTransformer×6 ──→ pred_noise [B, 600, 768]
    ↓
去噪 ──→ z_pred ≈ z_0
    ↓
ECGMAE.decoder ──→ pred_x [B, 12, 1000]  (重建信号)
```

---

## 关键约束与注意事项

### 1. 不要影响已有策略
- **不要修改** `train_ecg_contrastive()` 和 `train_ecg_mae()` 的函数签名和逻辑
- **不要修改** `ecg_encoder` 和 `ecg_encoder_mae` 的配置结构
- **不要删除** 已有的 checkpoint 文件（contrastive、mae 相关）
- Diffusion 的所有产物使用 `_diffusion` 后缀（如 `ecg_encoder_diffusion.pt`）

### 2. 数据兼容性
- Diffusion 使用与 MAE 相同的 `H5ECGDataset` 和 `ECGAugmentation(mode="weak")`
- 数据格式：`[B, 12, 1000]`，无需修改数据加载代码
- 如有分片数据（`use_shards: true`），同样适用

### 3. 内存与性能
- `ECGDiffusion` 包含完整的 `ECGMAE`（编码器+解码器）+ 扩散Transformer
- 参数量比 MAE 大约多 20-30%（主要来自扩散Transformer）
- 如果显存不足，可尝试：
  - 减小 `batch_size`（如 32 → 16）
  - 减小 `diffusion_depth`（如 6 → 4）
  - 开启 `use_amp: true`（半精度训练）

### 4. 训练时间
- Diffusion 训练速度与 MAE 相近（每步也是单次前向+反向）
- 推理时不需要多步去噪，只提取编码器（单步前向），与 MAE 相同

### 5. 调试建议
- 如果 `train_ecg_diffusion` 报错 `KeyError`，检查 `config["diffusion"]` 是否存在
- 如果编码器加载失败，检查 `ecg_encoder_diffusion` 配置是否与 `ecg_encoder_mae` 一致
- 如果显存 OOM，逐步减小 `batch_size` 或 `diffusion_depth`

---

## 验证清单

| 检查项 | 验证方法 |
|---|---|
| 配置文件包含diffusion参数 | `grep "diffusion" configs/default.yaml` |
| 新文件存在 | `ls models/diffusion_ecg.py losses/diffusion_loss.py` |
| 导入成功 | `python -c "from models import ECGDiffusion; from losses import LatentDiffusionLoss"` |
| 阶段一运行 | `python train.py --ecg_strategy diffusion --stage pretrain` |
| 编码器权重生成 | `ls checkpoints/ecg_encoder_diffusion.pt` |
| 阶段二运行 | `python train.py --ecg_strategy diffusion --stage align` |
| 阶段三运行 | `python train.py --ecg_strategy diffusion --stage finetune` |
| 评估运行 | `python evaluate.py --checkpoint ... --ecg_strategy diffusion` |
| 原有策略仍可用 | `python train.py --ecg_strategy contrastive --stage pretrain` |

---

## 故障排除

| 问题 | 可能原因 | 解决方案 |
|---|---|---|
| `ModuleNotFoundError: ECGDiffusion` | `models/__init__.py` 未更新 | 检查 `from .diffusion_ecg import ECGDiffusion` |
| `KeyError: 'diffusion'` | 配置文件缺少diffusion参数 | 按上文补充default.yaml |
| `CUDA out of memory` | 模型参数量大 | 减小batch_size或diffusion_depth |
| `encoder_state_dict` 键名不匹配 | 键名映射错误 | 检查 `encoder_blocks` → `blocks` 映射 |
| 损失不下降 | 学习率不当 | 尝试调整 `diffusion_lr`（如 1e-4 ~ 2e-4） |
| 阶段二加载失败 | 编码器checkpoint不存在 | 确保阶段一成功运行并保存了权重 |

---

## 预期实验结果

成功运行后，你应该能在以下路径找到结果：

```
checkpoints/
├── ecg_diffusion.pt                    # 完整扩散模型
├── ecg_encoder_diffusion.pt            # 提取的编码器（阶段二输入）
├── alignment_weights_diffusion.pt      # 对齐后的模型
└── finetune/
    ├── best_auroc_diffusion.pt         # 最佳AUROC模型
    ├── best_f1_diffusion.pt          # 最佳F1模型
    └── final_ecg_model_diffusion.pt  # 最终模型

outputs/
├── stage1d_diffusion_history.json     # 阶段一训练曲线
├── stage2_diffusion_history.json      # 阶段二训练曲线
└── stage3_finetune_diffusion_history.json  # 阶段三训练曲线
```

---

## 联系与参考

- 项目路径：`D:/AI_Project/cardiac_ecg_diagnosis`
- Diffusion 模型文件：`models/diffusion_ecg.py`
- Diffusion 损失文件：`losses/diffusion_loss.py`
- 训练入口：`train.py --ecg_strategy diffusion`
- 参考论文：Stable Diffusion (Rombach et al., CVPR 2022), Improved DDPM (Nichol & Dhariwal, 2021)

**祝实验顺利！** 🫀
