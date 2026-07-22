"""Verify that the runtime environment matches the locked dependency versions."""

import json
import os
import sys

# Allow importing project modules when running from scripts/.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import h5py
import numpy
import sklearn
import torch
import torchvision
import yaml


# These versions must match requirements.txt exactly.
LOCKED_VERSIONS = {
    "torch": "2.12.1",
    "torchvision": "0.27.1",
    "h5py": "3.16.0",
    "numpy": "2.4.6",
    "scikit-learn": "1.9.0",
    "PyYAML": "6.0.3",
}

REQUIRED_DATA_KEYS = ["pretrain_ecg_train", "train_matched", "val_matched", "test_matched"]
REQUIRED_H5_KEYS = ["ecg_key", "cxr_key", "label_key"]


def _normalize_version(v):
    """Strip local version identifiers (e.g. +cu126) for comparison."""
    return v.split("+")[0]


def check_versions():
    """Check installed package versions against locked versions."""
    results = {}
    all_ok = True

    installed = {
        "torch": _normalize_version(torch.__version__),
        "torchvision": _normalize_version(torchvision.__version__),
        "h5py": h5py.__version__,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "PyYAML": yaml.__version__,
    }

    for pkg, locked in LOCKED_VERSIONS.items():
        actual = installed.get(pkg, "not installed")
        ok = actual == locked
        results[pkg] = {"expected": locked, "actual": actual, "ok": ok}
        if not ok:
            all_ok = False

    return results, all_ok


def check_cuda():
    """Report CUDA availability and version."""
    return {
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }


def check_data_paths(config_path: str = "configs/default.yaml"):
    """Check that required H5 files and keys exist."""
    from utils.config import load_config

    config = load_config(config_path)
    results = {}
    for key in REQUIRED_DATA_KEYS:
        path = config.get(key)
        exists = os.path.exists(path) if path else False
        results[key] = {"path": path, "exists": exists}

    # Probe keys in the first available paired H5.
    for key in ["train_matched", "val_matched", "test_matched"]:
        path = config.get(key)
        if path and os.path.exists(path):
            try:
                with h5py.File(path, "r") as f:
                    for k in REQUIRED_H5_KEYS:
                        h5_key = config.get(k)
                        results[f"{key}.{h5_key}"] = {
                            "exists": h5_key in f,
                            "shape": list(f[h5_key].shape) if h5_key in f else None,
                        }
            except Exception as e:
                results[f"{key}.error"] = str(e)
            break

    return results, all(r.get("exists", True) for r in results.values() if isinstance(r, dict))


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="environment_check.json")
    args = parser.parse_args()

    version_results, versions_ok = check_versions()
    cuda_info = check_cuda()
    data_results, data_ok = check_data_paths(args.config)

    report = {
        "python_version": sys.version,
        "versions": version_results,
        "cuda": cuda_info,
        "data": data_results,
        "overall_ok": versions_ok and data_ok,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nEnvironment check saved to {args.output}")
    if not report["overall_ok"]:
        print("WARNING: environment check failed. Do not start training until versions and data paths match.")
        sys.exit(1)
    else:
        print("Environment check passed.")


if __name__ == "__main__":
    main()
