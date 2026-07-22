"""Main training script for the full cross-modal diagnosis pipeline."""

import argparse
import os

from trainers import train_alignment, train_cxr_teacher, train_ecg_contrastive, train_ecg_diffusion, train_ecg_mae, train_finetune, train_finetune_v3
from utils.common import setup_reproducibility
from utils.config import load_config, save_config, validate_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config YAML")
    parser.add_argument("--stage", default="all", choices=["all", "pretrain", "align", "finetune", "finetune_v3", "finetune_v4"])
    parser.add_argument("--ecg_strategy", default="contrastive", choices=["contrastive", "mae", "diffusion"])
    parser.add_argument("--device", default=None, help="Override device")
    parser.add_argument("--skip_cxr", action="store_true", help="Skip CXR teacher pretraining if checkpoint exists")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (default from config)")

    # Convenience overrides for quick ablations (4-class vs 5-class, loss, epochs, batch size, etc.)
    parser.add_argument("--num_classes", type=int, default=None, help="Override number of classes")
    parser.add_argument("--class_indices", type=int, nargs="+", default=None, help="Override class label column indices to keep (e.g. 0 1 3 4)")
    parser.add_argument("--class_names", type=str, nargs="+", default=None, help="Override class names")
    parser.add_argument("--skip_alignment", action="store_true", help="Skip stage 2: load stage1 encoder directly in stage3")
    parser.add_argument("--finetune_loss", type=str, default=None, choices=["bce", "focal", "asl", "combined"], help="Override stage3 loss type")
    parser.add_argument("--finetune_epochs", type=int, default=None, help="Override fine-tune epochs")
    parser.add_argument("--diffusion_epochs", type=int, default=None, help="Override diffusion pretrain epochs")
    parser.add_argument("--alignment_epochs", type=int, default=None, help="Override alignment epochs")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--pretrain_batch_size", type=int, default=None, help="Override pretrain batch size")
    parser.add_argument("--num_samples", type=int, default=None, help="Override number of training samples (for quick tests)")
    parser.add_argument("--num_samples_val", type=int, default=None, help="Override number of validation samples")
    parser.add_argument("--use_amp", action="store_true", help="Enable automatic mixed precision")
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic mode")
    parser.add_argument("--no_deterministic", action="store_true", help="Disable deterministic mode")
    parser.add_argument("--experiment_name", type=str, default=None, help="Tag for output filenames")
    args = parser.parse_args()

    config = load_config(args.config)
    validate_config(config)

    # Apply CLI overrides to the loaded config.
    if args.num_classes is not None:
        config["num_classes"] = args.num_classes
        config["classifier"]["num_classes"] = args.num_classes
        if "prototype_loss" in config:
            config["prototype_loss"]["num_classes"] = args.num_classes
    if args.class_indices is not None:
        config["class_indices"] = list(args.class_indices)
    if args.class_names is not None:
        config["class_names"] = list(args.class_names)
    if args.skip_alignment:
        config["skip_alignment"] = True
    if args.finetune_loss is not None:
        config["finetune_loss"] = {"type": args.finetune_loss}
    if args.finetune_epochs is not None:
        config["finetune_epochs"] = args.finetune_epochs
    if args.diffusion_epochs is not None:
        config["diffusion_epochs"] = args.diffusion_epochs
    if args.alignment_epochs is not None:
        config["alignment_epochs"] = args.alignment_epochs
    if args.patience is not None:
        config.setdefault("early_stopping", {})
        config["early_stopping"]["patience"] = args.patience
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.pretrain_batch_size is not None:
        config["pretrain_batch_size"] = args.pretrain_batch_size
    if args.num_samples is not None:
        config["num_samples"] = args.num_samples
    if args.num_samples_val is not None:
        config["num_samples_val"] = args.num_samples_val
    if args.use_amp:
        config["use_amp"] = True
    if args.deterministic:
        config["deterministic"] = True
    if args.no_deterministic:
        config["deterministic"] = False
    if args.experiment_name is not None:
        config["experiment_name"] = args.experiment_name

    device = args.device if args.device else (config.get("device", "cuda") if __import__("torch").cuda.is_available() else "cpu")
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    deterministic = config.get("deterministic", True)

    # Reproducibility setup BEFORE any model/data initialization.
    setup_reproducibility(seed=seed, deterministic=deterministic)

    os.makedirs(config.get("checkpoint_dir", "./checkpoints"), exist_ok=True)
    os.makedirs(config.get("output_dir", "./outputs"), exist_ok=True)

    # Save the exact config used for this run to the checkpoint directory.
    save_config(config, os.path.join(config["checkpoint_dir"], "config_used.yaml"))

    print(f"Using device: {device}")
    print(f"ECG strategy: {args.ecg_strategy}")
    print(f"Seed: {seed}, deterministic: {deterministic}")

    # Stage 1: Pretraining
    if args.stage in ("all", "pretrain"):
        if args.ecg_strategy == "contrastive":
            train_ecg_contrastive(config, device)
        elif args.ecg_strategy == "diffusion":
            train_ecg_diffusion(config, device)
        else:
            train_ecg_mae(config, device)

        cxr_ckpt = os.path.join(config["checkpoint_dir"], "cxr_teacher_pretrained.pt")
        if args.skip_cxr and os.path.exists(cxr_ckpt):
            print("Skipping CXR teacher pretraining, using existing checkpoint.")
        else:
            train_cxr_teacher(config, device)

    # Stage 2: Alignment
    if args.stage in ("all", "align"):
        train_alignment(config, ecg_strategy=args.ecg_strategy, device=device)

    # Stage 3: Fine-tune
    if args.stage in ("all", "finetune"):
        train_finetune(config, ecg_strategy=args.ecg_strategy, device=device)

    # Stage 3 v3/v4: Fine-tune v3/v4 (speed + F1 focused)
    if args.stage in ("finetune_v3", "finetune_v4"):
        train_finetune_v3(config, ecg_strategy=args.ecg_strategy, device=device)

    print("\nTraining pipeline completed.")


if __name__ == "__main__":
    main()
