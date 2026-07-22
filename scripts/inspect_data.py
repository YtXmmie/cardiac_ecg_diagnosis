"""Inspect MIMIC H5 files and report shapes / keys / statistics."""

import argparse
import os

import h5py
import numpy as np


def inspect_file(path: str, max_samples: int = 5):
    print("\n" + "=" * 70)
    print(f"FILE: {os.path.basename(path)}")
    print("=" * 70)
    with h5py.File(path, "r") as f:
        keys = list(f.keys())
        print(f"Keys ({len(keys)}): {keys}")
        for k in keys:
            d = f[k]
            print(f"\n  Key: {k}")
            print(f"    Shape: {d.shape}")
            print(f"    Dtype: {d.dtype}")
            print(f"    Compression: {d.compression}")
            if len(d.shape) > 0 and d.shape[0] > 0:
                n = min(max_samples, d.shape[0])
                for i in range(n):
                    sample = d[i]
                    if hasattr(sample, "shape"):
                        print(f"    Sample {i}: shape={sample.shape}, dtype={sample.dtype}")
                        if np.issubdtype(sample.dtype, np.number):
                            print(
                                f"      min={sample.min():.4f}, max={sample.max():.4f}, "
                                f"mean={sample.mean():.4f}, std={sample.std():.4f}"
                            )
                            if sample.size < 20:
                                print(f"      values={sample}")
                    else:
                        print(f"    Sample {i}: {sample}")
        # Check length consistency
        lens = [f[k].shape[0] for k in keys if len(f[k].shape) > 0]
        if len(set(lens)) > 1:
            print(f"\n  WARNING: inconsistent first dimensions across keys: {dict(zip(keys, lens))}")
        else:
            print(f"\n  All keys share first dimension: {lens[0] if lens else 'N/A'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="D:/MIMIC", help="Directory containing .h5 files")
    parser.add_argument("--max_samples", type=int, default=3, help="Number of samples to print per key")
    args = parser.parse_args()

    files = [
        "pretrain_ecg_train.h5",
        "pretrain_ecg_val.h5",
        "train_matched.h5",
        "val_matched.h5",
        "test_matched.h5",
    ]
    for fname in files:
        path = os.path.join(args.data_dir, fname)
        if os.path.exists(path):
            inspect_file(path, args.max_samples)
        else:
            print(f"\n{path} not found, skipping.")


if __name__ == "__main__":
    main()
