"""Configuration utilities."""

import datetime
import os
from typing import Any, Dict, List

import yaml


def load_config(path: str) -> dict:
    """Load YAML config, resolve relative paths, and fill defaults."""
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    cwd = os.getcwd()
    path_keys = [
        "pretrain_ecg_train",
        "pretrain_ecg_val",
        "pretrain_ecg_train_shards",
        "train_matched",
        "val_matched",
        "test_matched",
        "checkpoint_dir",
        "output_dir",
        "data_dir",
    ]
    for key in path_keys:
        if key in config and config[key] is not None:
            config[key] = _resolve(config[key], cwd)

    config = _fill_defaults(config)
    return config


def _fill_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Fill missing optional config keys with safe defaults."""
    defaults = {
        "seed": 42,
        "deterministic": True,
        "use_warmup": True,
        "warmup_epochs": 5,
        "gradient_clip": 1.0,
        "use_amp": False,
        "use_shards": False,
        "shard_size": 5000,
        "num_workers": 4,
        "prefetch_factor": 2,
        "pin_memory": True,
        "early_stopping": {"patience": 5, "min_delta": 1e-4, "save_best_state": True},
        "class_names": ["Cardiomegaly", "Effusion", "Edema", "Atelectasis", "Consolidation"],
        "pass_criteria": {
            "min_macro_auroc": 0.70,
            "min_macro_auprc": 0.35,
            "min_macro_f1": 0.30,
        },
    }
    for key, value in defaults.items():
        config.setdefault(key, value)

    # Ensure nested defaults are present.
    if "early_stopping" in config and config["early_stopping"] is None:
        config["early_stopping"] = defaults["early_stopping"]
    if "pass_criteria" in config and config["pass_criteria"] is None:
        config["pass_criteria"] = defaults["pass_criteria"]

    return config


def validate_config(config: Dict[str, Any], required_keys: List[str] = None) -> None:
    """Validate that required keys exist in the config."""
    if required_keys is None:
        required_keys = [
            "data_dir",
            "pretrain_ecg_train",
            "train_matched",
            "val_matched",
            "test_matched",
            "ecg_key",
            "cxr_key",
            "label_key",
            "fs",
            "signal_length",
            "ecg_input_channels",
            "cxr_input_size",
            "num_classes",
            "ecg_encoder",
            "cxr_encoder",
            "classifier",
            "mae",
            "prototype_loss",
        ]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")


def save_config(config: Dict[str, Any], path: str):
    """Save config to YAML, adding a run_id and timestamp if not present."""
    config = dict(config)
    if "run_id" not in config:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        config["run_id"] = f"run_{timestamp}"
    if "saved_at" not in config:
        config["saved_at"] = datetime.datetime.now().isoformat()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)


def _resolve(value, base_dir):
    if isinstance(value, str):
        if not os.path.isabs(value):
            return os.path.abspath(os.path.join(base_dir, value))
        return value
    return value
