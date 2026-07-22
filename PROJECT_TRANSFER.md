# Cardiac ECG Diagnosis — 项目交接文档 / 项目总览

> 基于 `D:\project\cardiac_ecg_diagnosis` 生成。
> 本项目实现了一个跨模态教师-学生框架：训练一个 CXR+ECG 教师模型，将 ECG 分支对齐到 CXR 表征，然后部署一个仅使用 ECG 的学生模型进行多标签心脏疾病诊断。

---

## 0. 开始前的关键背景

**任务分工：**

- 实际的超参数调优与全规模模型训练正在队友的机器上运行。
- 本机（`D:\project\cardiac_ecg_diagnosis`）仅包含在 512 个样本上以极少 epoch 训练得到的 **小型演示检查点（demo checkpoints）**。
- **因此，这里的模型性能故意做得很差**（AUROC 约 0.5–0.6，接近随机）。这对当前用户来说是预期且可接受的，其职责是构建 **演示/展示网站**，而非训练最终模型。
- 当其他 AI 修改本项目时，**不要** 试图提升演示检查点的性能。重点应放在：
  1. 让 Streamlit 演示程序（`demo_app.py`）稳健且可展示。
  2. 确保推理流水线能够配合任意提供的检查点正常运行。
  3. 除非明确要求，否则不要改动完整训练配置（`configs/default.yaml`），因为队友使用该文件进行真实训练。

**快速定位：**

- 快速端到端完整性检查：`python test_pipeline.py`。
- 交互式演示：`streamlit run demo_app.py`。
- 真实训练：队友在其机器上运行 `python train.py --config configs/default.yaml --ecg_strategy {contrastive|mae}`。

## 1. 项目结构

```
cardiac_ecg_diagnosis/
├── .venv/                          # Windows venv with Python 3.13.13 + PyTorch 2.12.1+cu126
├── checkpoints/                    # Full-training artifacts (~113 MB total)
├── checkpoints_demo/               # Demo artifacts (~1.4 GB total; includes full MAE)
├── configs/                        # YAML configurations (8 files)
├── data/                           # H5 datasets, transforms, samplers, sharding
├── explainability/                 # t-SNE/UMAP, class-separation metrics
├── inference/                      # Reusable inference module
├── losses/                         # InfoNCE, AHNP, MAE reconstruction, prototype
├── models/                         # Encoders, MAE, projection/classification heads
├── outputs/                        # Not currently present
├── outputs_demo/                   # Demo eval logs + t-SNE PNGs
├── trainers/                       # Three-stage training loop
├── utils/                          # Config loader, seeding, param counting
├── demo_app.py                     # Streamlit interactive demo
├── evaluate.py                     # Offline evaluation + t-SNE
├── inspect_data.py                 # H5 schema inspector
├── rechunk_matched.py              # Per-sample chunking for paired H5 files
├── requirements.txt                # Python dependencies
├── run_strategy1.ps1 / run_strategy2.ps1
├── run_stage1a.ps1                 # Stage 1a with backup
├── compare_strategies.ps1          # Evaluate both strategies
├── setup_env.ps1                   # Windows env setup
├── test_*.py                       # Module, data, pipeline, inference tests
├── README.md (Chinese) / DEMO.md (English)
└── cxr_pretrain_20epoch.log / demo_strategy*.log
```

---

## 2. 配置文件

| Config | Purpose | Key differences |
|--------|---------|-----------------|
| `default.yaml` | Full experiment, full model | 20/20/20/20/30 epochs, batch 32, workers 4, `num_samples: null`, full MAE decoder (512/8/16), paths use `_rechunked.h5` |
| `demo.yaml` | Fast demo, strategy 1 | 2/2/2/2/3 epochs, `num_samples: 512`, writes to `checkpoints_demo/outputs_demo`, batch 32, workers 4 |
| `demo_mae.yaml` | Fast demo, strategy 2 | Same epochs/samples as demo.yaml, but **batch_size=8**, **num_workers=0**, lighter MAE decoder (`decoder_embed_dim=256`, `decoder_depth=4`, `decoder_num_heads=8`) to fit 8 GB VRAM |
| `quick_test.yaml` | Tiny sanity check | Small model (`embed_dim=128`, depth=2), 64 samples, 1 epoch per stage, `use_shards: false`, non-rechunked paths |
| `benchmark.yaml` | Speed benchmark | 1024 samples, only stage 1a runs (contrastive epochs=1, rest 0), 8 workers |
| `cxr_pretrain_20epoch.yaml` | Train only CXR teacher | `cxr_pretrain_epochs: 20`, others 0 |
| `cxr_speed_test.yaml` | CXR speed test | `cxr_pretrain_epochs: 1`, others 0 |
| `stage1a_only.yaml` | Train only ECG contrastive | `ecg_contrastive_epochs: 20`, 8 workers + prefetch 4, auto-backup script |

Common data settings: `fs=500`, `signal_length=1000`, `ecg_input_channels=12`, `cxr_input_size=224`, `num_classes=5`, keys `ecg`/`images`/`labels`.

---

## 3. 数据加载

### 3.1 `data/h5_dataset.py`

基于 `_H5DatasetBase` 实现的三个 dataset 类，该类负责管理 **worker 本地延迟加载的 H5 句柄**：
- 仅在进程内首次调用 `_get_file()` 时打开 `h5py.File(..., "r", libver="latest", swmr=True)`。
- 检测 PID 变化，以便在 worker fork/spawn 后重新打开句柄。
- `__getstate__/__setstate__` 会清空句柄，保证 pickle 安全。

**H5ECGDataset** — 无配对 ECG，用于自监督预训练。
- 期望形状：`(N, 12, 1000)`。
- 若提供 transform，返回两个增强视图 `(v1, v2)`。
- `_load_ecg` 归一化为 `[C, T]`，必要时转置，并按最近邻索引重采样到 `signal_length`。

**CXROnlyDataset** — 仅 CXR 与标签。
- 加载 `images` 键，将 `(H,W,3)` 转置为 `(3,H,W)`，并应用 `cxr_transform`。
- 加载 `labels` 键，形状为 `(N, 5)` 的多标签。

**H5PairedDataset** — 成对 ECG+CXR+labels。
- `stage` 控制返回内容：
  - `pretrain_ecg`: 返回 `(ecg_aug1, ecg_aug2)`
  - `pretrain_cxr`: 返回 `(cxr, labels)`
  - `alignment`: 返回 `(ecg, cxr, labels)`
  - `finetune`: 返回 `(ecg, labels)`

### 3.2 `data/sharded_dataset.py`

**ShardedECGDataset** 将大型预训练 H5 拆分为多个小 shard（`shard_*.h5`），每个 shard 大小为 `shard_size`（默认 5000）。
- 每个 shard 使用 lzf 压缩。
- 按 shard 缓存 worker 本地句柄（以 shard 索引为键的字典 `_handles`）。
- `_shard_and_offset(idx)` 将全局索引映射为 shard + 本地偏移。
- `create_ecg_shards(src, dst, shard_size, ecg_key)` 在缺失时生成 shards。

### 3.3 `data/transforms.py`

**ECGAugmentation**
- 默认操作：`scale_amp`、`baseline`、`noise`（每次调用顺序随机打乱）。
- 可选：`scale_time`（开销较大的插值）、`jitter`（弱模式下跳过）。
- 输入/输出：`[C, T]` torch.Tensor。

**CXRTransform**
- 通过双线性插值 resize 到 `(img_size, img_size)`。
- 训练模式下进行随机水平翻转。
- ImageNet 归一化：mean `[0.485,0.456,0.406]`，std `[0.229,0.224,0.225]`。

### 3.4 `data/samplers.py`

**PairedBatchSampler** — 构建包含正样本对 + 每个对一个负样本的 batch。
- 按唯一标签元组对索引分组。
- 每个 batch：`num_pos_pairs=4` 个正样本对（8 个样本）+ 4 个负样本，截断至 `batch_size`。
- 若不存在任何具有 >=2 样本的标签，则回退到 shuffle=True 的 DataLoader。

### 3.5 H5 file layout

| File | Keys | Shapes | Notes |
|------|------|--------|-------|
| `pretrain_ecg_train.h5` | `ecg` | `(573126, 12, 1000)` | Unpaired ECG |
| `pretrain_ecg_val.h5` | `ecg` | `(142983, 12, 1000)` | Unpaired ECG |
| `train_matched.h5` | `ecg`, `images`, `labels` | `(44628, 12, 1000)`, `(44628, 3, 224, 224)`, `(44628, 5)` | Original chunked |
| `val_matched.h5` | same | 6656 samples | Original chunked |
| `test_matched.h5` | same | 12712 samples | Original chunked |
| `*_rechunked.h5` | same keys | same shapes | Per-sample chunks for fast random access |

`rechunk_matched.py` 重写任意 H5，使 `ecg`/`images`/`labels` 的 chunk 为 `(1, ...)`，并以 batch 64 复制。

---

## 4. 模型

### 4.1 `models/encoders.py`

**ECGEncoder** — 统一入口，可选择 strategy。

```python
ECGEncoder(
    strategy="contrastive" | "mae",
    input_channels=12,
    signal_length=1000,
    patch_size=20,
    embed_dim=768,
    depth=12,
    num_heads=12,
    feature_dim=512,
)
# Forward: x [B, C, T] -> [B, feature_dim]
```

- **Contrastive strategy**: `ResNet1D`
  - `Conv1dSamePadding` -> BN -> ReLU。
  - 8 个 `BasicBlock1D` 块（kernel 16，第一个 block stride 2）。
  - 最终 1x1 conv 映射到 `feature_dim`，adaptive avg pool -> `[B, feature_dim]`。
- **MAE strategy**: ViT encoder
  - `PatchEmbed1D` 将 ECG 视为单通道图像 `[B, 1, 12, 1000]`。
  - Patches `(1, 20)` -> `num_patches = 12 * 50 = 600`。
  - 可学习 `pos_embed` `[1, 600, embed_dim]`。
  - `depth` 个 Transformer blocks（pre-norm，MLP ratio 4，GELU）。
  - Mean pooling + `feature_proj` -> `[B, feature_dim]`。

**CXREncoder**

```python
CXREncoder(backbone="resnet50", pretrained=True, feature_dim=512)
# Forward: x [B, 3, 224, 224] -> [B, feature_dim]
```

- 使用 `torchvision.models.resnet50(weights=IMAGENET1K_V1 if pretrained)`。
- 移除最终 FC，保留全局 avg pool，再接 `nn.Linear(2048, feature_dim)`。

### 4.2 `models/mae.py`

**ECGMAE**

```python
ECGMAE(
    img_size=(12, 1000), patch_size=(1, 20),
    embed_dim=768, encoder_depth=12, encoder_num_heads=12,
    decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
    mask_ratio=0.75,
)
# Forward: x [B, C, T] -> pred [B, C, T], mask [B, L], latent [B, Lv, D]
```

- 随机掩码：对均匀噪声排序，保留 `1 - mask_ratio` 的 patches。
- Encoder 仅在可见 patches 上运行。
- Decoder 是一个独立的浅层 ViT，处理全部可见 token + mask token，并通过 `ids_restore` 重排。
- `reconstruction_head` 将 decoder token 映射为 `patch_len`（20）个值。
- `unpatchify` 重塑回 `[B, C, T]`。
- `encoder_state_dict()` 仅返回 encoder 参数，用于迁移到 `ECGEncoder(strategy='mae')`（重命名 `encoder_blocks` -> `blocks`，`encoder_norm` -> `norm`）。

### 4.3 `models/projection_heads.py`

```python
ProjectionHead(input_dim, hidden_dim=256, output_dim=128)
# Forward -> L2-normalized [B, output_dim]
```

Linear -> BN -> ReLU -> Linear，然后 `F.normalize(..., dim=1)`。

### 4.4 `models/classifiers.py`

```python
ClassificationHead(input_dim, num_classes, dropout=0.3)
# Forward -> [B, num_classes] logits
```

Linear( input_dim -> 256 ) -> ReLU -> Dropout -> Linear(256 -> num_classes)。

---

## 5. 损失函数

### 5.1 `losses/contrastive.py`

**InfoNCELoss**
- 两个视图上的对称 InfoNCE：`sim = z_i @ z_j.T / temperature`。
- 标签为 `[0, 1, ..., B-1]`；对两个方向取平均。

**AHNPSupervisedCMA** (Adaptive Hard Negative Penalty)
- ECG 与 CXR 嵌入之间的有监督跨模态对齐。
- 对每个 anchor，正样本 = 相同标签，负样本 = 不同标签。
- 维护负样本相似度的 EMA（`neg_mean`、`neg_var`）以计算阈值 = mean + sqrt(var)。
- 超过阈值的 hard negatives 按 `1 + beta * hardness` 加权。
- 返回对 anchors 的 mean log-softmax 风格损失。
- 多标签输入通过 `argmax(dim=1)` 转换。

### 5.2 `losses/reconstruction.py`

**MAEReconstructionLoss**
- 将 pred/target patchify，可选地对 pixels 归一化。
- 每个 patch 的 MSE，由 `mask` 加权（1 = masked），按 mask 求和归一化。

### 5.3 `losses/prototype.py`

**PrototypeContrastiveLoss**
- 学习 `num_classes` 个 `feature_dim` 维的原型向量。
- 以动量更新原型（前 100 个样本每类动量 0.5，之后 0.9）。
- 计算特征与原型的相似度 / temperature。
- 返回基于原型的标准交叉熵风格对比损失。

---

## 6. 训练器

所有 trainer 使用 `AdamW` + `CosineAnnealingLR`、tqdm 进度条、可选 AMP（`use_amp`）。

### 6.1 `trainers/stage1_pretrain.py`

**`train_ecg_contrastive(config, device)`**
- Dataset: `ShardedECGDataset` 或 `H5ECGDataset` 加载 `pretrain_ecg_train`。
- Transform: `ECGAugmentation(mode="strong")`。
- Model: `ECGEncoder(strategy="contrastive")` + `ProjectionHead`。
- Loss: `InfoNCELoss`。
- 保存 `checkpoints/ecg_encoder_contrastive.pt`。

**`train_ecg_mae(config, device)`**
- Dataset: 相同 ECG loader。
- Transform: `ECGAugmentation(mode="weak")`。
- Model: `ECGMAE(**config["mae"])`。
- Loss: `MAEReconstructionLoss`。
- 保存完整 MAE `ecg_mae.pt`，然后提取 encoder 权重到 `ECGEncoder(strategy="mae")` 并保存 `ecg_encoder_mae.pt`。
- 提取后显式执行 `del mae; torch.cuda.empty_cache()`。

**`train_cxr_teacher(config, device)`**
- Dataset: `CXROnlyDataset` 加载 `train_matched`。
- Model: `CXREncoder` + `ClassificationHead`。
- Loss: `F.binary_cross_entropy_with_logits`。
- 保存 `cxr_teacher_pretrained.pt`，包含 encoder 和 classifier 的 state dicts。

### 6.2 `trainers/stage2_alignment.py`

**`train_alignment(config, ecg_strategy, device)`**
- Dataset: `H5PairedDataset(stage="alignment")` 加载 `train_matched`。
- Sampler: 优先尝试 `PairedBatchSampler`；失败则回退到 shuffle 的 DataLoader。
- 加载 `ecg_encoder_{strategy}.pt` 与 `cxr_teacher_pretrained.pt["encoder"]`。
- 冻结 CXR encoder（`requires_grad=False`，`eval()`）。
- 训练 ECG encoder + 两个 projection heads。
- Loss: `loss_ahnp + 0.2 * loss_proto`。
- Optimizer 参数组：
  - `ecg_proj`, `cxr_proj`: `alignment_lr * 3`
  - `ecg_encoder`: `alignment_lr / 10`
- 保存 `alignment_weights_{strategy}.pt`，包含 encoder + 两个 projection heads。

### 6.3 `trainers/stage3_finetune.py`

**`train_finetune(config, ecg_strategy, device)`**
- Datasets: `H5PairedDataset(stage="finetune")` 加载 train/val matched。
- 将 `alignment_weights_{strategy}.pt["ecg_encoder"]` 加载到 `ECGEncoder`。
- 新建 `ClassificationHead`；端到端训练 encoder + classifier。
- Loss: `F.binary_cross_entropy_with_logits`。
- 按验证损失保存最佳模型到 `final_ecg_model_{strategy}.pt`（包含 encoder、classifier、完整 config）。

---

## 7. 推理

### 7.1 `inference/inference.py`

**`load_model(checkpoint_dir, strategy, device)`**
- 加载 `final_ecg_model_{strategy}.pt`。
- 从 checkpoint 读取 config，否则回退到 `checkpoint_dir/config.yaml`，再使用默认值。
- 构建 `ECGEncoder(strategy)` + `ClassificationHead`，解析 state-dict 键（`encoder`、`encoder_state_dict`、`ecg_encoder`、`model` / `classifier`、`classifier_state_dict`、`classifier_head`）。
- 返回 `ECGDiagnosisModel` wrapper，处于 eval 模式，并附加 `.config` 与 `.strategy`。

**`ECGTransform(fs, signal_length, mode)`**
- 重采样到 `signal_length`。
- `mode="train"`：应用 `ECGAugmentation(mode="weak")`。
- `mode="test"`：确定性的逐导联 z-score 归一化。

**`predict_from_h5(model, h5_path, index, device, ...)`**
- 打开 H5，加载单个 ECG 样本，将形状归一化为 `[C, T]`，z-score 后运行模型。
- 返回 `(probs: np.ndarray [num_classes], original_signal: np.ndarray [C, T])`。

### 7.2 `demo_app.py`

Streamlit 应用（`streamlit run demo_app.py`）：
- 侧边栏：选择 strategy、checkpoint 目录、test H5 路径、device、样本索引、概率阈值。
- 点击按钮加载模型，并缓存在 `st.session_state` 中。
- 主面板：预测概率条形图 + 表格（按阈值高亮）、Lead II 波形图。
- 默认测试文件：`D:/MIMIC/test_matched_rechunked.h5`。

---

## 8. 评估

### 8.1 `evaluate.py`

Usage:
```powershell
python evaluate.py --config configs/default.yaml --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test --tsne
```

- 加载 checkpoint，从文件名（`_mae`）或 `--ecg_strategy` 推断 strategy。
- 由 `H5PairedDataset(stage="finetune")` 构建 eval DataLoader。
- 运行 `evaluate_model(encoder, classifier, loader, device, class_names)`：
  - 计算每类 AUROC、AUPRC、F1、Accuracy。
  - 计算宏平均。
- 提取特征并打印类分离指标（silhouette、inter/intra distance、separation ratio）。
- 若带 `--tsne`：生成并排的 t-SNE 图，比较 random-init baseline encoder 与训练后 encoder，保存到 `outputs/tsne_{split}_{strategy}.png`。

---

## 9. 可解释性

### 9.1 `explainability/analyzer.py`

**`extract_features(encoder, classifier, dataloader, device, max_batches=None)`**
- 返回包含 `features`、`probs`、`labels`（numpy）的字典。

**`compute_class_separation_metrics(features, labels)`**
- 将多标签转为 argmax 类别。
- 计算 silhouette score、mean inter-class distance、mean intra-class distance、separation ratio。

**`plot_tsne_comparison(features_before, features_after, labels, class_names, save_path)`**
- 并排 t-SNE（`perplexity=min(30, N-1)`）。

**`plot_umap_cross_modal(ecg_features, cxr_features, labels, save_path, n_points=500)`**
- 可选的成对 ECG/CXR 特征 UMAP；绘制对齐线。

**`plot_label_distribution(labels, class_names, save_path)`**
- 类别数量条形图。

---

## 10. 测试

| Test | What it checks |
|------|----------------|
| `test_modules.py` | Forward shapes of ECGEncoder (both strategies), CXREncoder, ProjectionHead, ClassificationHead, ECGMAE, all losses. |
| `test_data.py` | Loads `H5ECGDataset` and `H5PairedDataset` from `D:/MIMIC`, builds DataLoader, prints shapes. |
| `test_pipeline.py` | End-to-end synthetic H5 pipeline (both strategies, tiny models, 1 epoch each stage) on CPU. |
| `test_inference.py` | Loads demo checkpoints and runs `predict_from_h5` for both strategies. |
| `test_shards.py` | Creates shards from synthetic H5 and loads with `ShardedECGDataset` + multi-worker DataLoader. |
| `test_cxr_only.py` | Loads `CXROnlyDataset` from `D:/MIMIC`. |

---

## 11. 工具函数

### 11.1 `utils/config.py`
- `load_config(path)`: YAML safe load + 针对 CWD 解析 data/checkpoint/output 键的相对路径。

### 11.2 `utils/common.py`
- `set_seed(seed)`: 设置 random/numpy/torch/cudnn 种子。
- `count_parameters(model)`: 统计可训练参数数量。

---

## 12. 检查点与输出

### 12.1 `checkpoints/` (full training)

| File | Size | Description |
|------|------|-------------|
| `alignment_weights_contrastive.pt` | 4.24 MB | Stage 2 weights (ECG encoder + projections) |
| `alignment_weights_mae.pt` | 1.97 MB | Stage 2 weights for MAE strategy |
| `cxr_teacher_pretrained.pt` | 94.5 MB | CXR teacher encoder + classifier |
| `ecg_encoder_contrastive.pt` | 4.15 MB | Stage 1a contrastive encoder |
| `ecg_encoder_contrastive_backup_20260623_091132.pt` | 4.15 MB | Backup from `run_stage1a.ps1` |
| `ecg_encoder_mae.pt` | 1.89 MB | Extracted ViT encoder from MAE |
| `ecg_mae.pt` | 2.40 MB | Full MAE model |
| `final_ecg_model_contrastive.pt` | 4.29 MB | Final ECG-only model (encoder+classifier+config) |
| `final_ecg_model_mae.pt` | 2.02 MB | Final ECG-only model for MAE strategy |

### 12.2 `checkpoints_demo/` (demo)

因 demo 使用了完整 768-dim MAE 模型，文件更大：

| File | Size |
|------|------|
| `alignment_weights_contrastive.pt` | 5.52 MB |
| `alignment_weights_mae.pt` | 328.99 MB |
| `cxr_teacher_pretrained.pt` | 94.5 MB |
| `ecg_encoder_contrastive.pt` | 4.25 MB |
| `ecg_encoder_mae.pt` | 327.73 MB |
| `ecg_mae.pt` | 339.64 MB |
| `final_ecg_model_contrastive.pt` | 4.76 MB |
| `final_ecg_model_mae.pt` | 328.24 MB |

### 12.3 `outputs_demo/`

| File | Size | Note |
|------|------|------|
| `eval_contrastive.log` | ~1.6 KB | Per-class metrics + separation scores |
| `eval_mae.log` | ~1.6 KB | Per-class metrics + separation scores |
| `streamlit_test.log` | small | Startup smoke-test log |
| `tsne_test_contrastive.png` | 1.03 MB | t-SNE comparison |
| `tsne_test_mae.png` | 1.05 MB | t-SNE comparison |

`outputs/` 目录当前不存在。

---

## 13. 依赖与环境

**`requirements.txt`**:
```
torch>=2.0.0
torchvision>=0.15.0
h5py>=3.8.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
umap-learn>=0.5.3
tqdm>=4.65.0
PyYAML>=6.0
pandas>=2.0.0
streamlit>=1.25.0
```

**已安装于 `.venv/`：**
- Python 3.13.13
- torch 2.12.1+cu126, torchvision 0.27.1+cu126
- h5py 3.16.0, numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0
- matplotlib 3.11.0, seaborn 0.13.2, umap-learn 0.5.12
- tqdm 4.68.3, PyYAML 6.0.3, pandas 3.0.3, streamlit 1.58.0

`setup_env.ps1` 创建 venv，安装 requirements，然后从 CUDA 12.6 wheel index 重新安装 GPU 版 PyTorch。

---

## 14. 训练流程总结

1. **Stage 1a/b** — ECG 自监督预训练：
   - Strategy 1: contrastive (CroMoTEX) -> `ecg_encoder_contrastive.pt`
   - Strategy 2: MAE reconstruction (ECCL) -> `ecg_mae.pt` + `ecg_encoder_mae.pt`
2. **Stage 1c** — CXR 有监督教师预训练 -> `cxr_teacher_pretrained.pt`
3. **Stage 2** — 跨模态对齐：
   - 冻结 CXR teacher，使用 AHNP + prototype loss 训练 ECG encoder + projection heads
   - -> `alignment_weights_{strategy}.pt`
4. **Stage 3** — 仅 ECG 微调：
   - 移除 CXR 分支，添加 classifier，在 ECG+labels 上训练
   - -> `final_ecg_model_{strategy}.pt`

---

## 15. 类别名称

默认 5 类顺序（MIMIC-CXR）：
1. Cardiomegaly
2. Effusion
3. Edema
4. Atelectasis
5. Consolidation

可通过 `config["class_names"]` 覆盖；`inference/inference.py` 提供 `DEFAULT_CLASS_NAMES`。
