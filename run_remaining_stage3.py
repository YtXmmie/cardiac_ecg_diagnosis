"""Run the remaining Diffusion stage3 experiments with the optimized config.

Stage1 diffusion pretraining and stage2 alignment are already completed.
This script runs the 3 remaining stage3 fine-tuning variants:
  1. 4-class with alignment (restarted after phase-3 slowdown)
  2. 5-class skip-alignment (comparison)
  3. 5-class with alignment (comparison)
"""

import os
import subprocess
import sys

BASE = "D:/AI_Project/cardiac_ecg_diagnosis"


def run(cmd):
    print("\n" + "=" * 70)
    print(f">>> {' '.join(cmd)}")
    print("=" * 70)
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        print(f"\nCommand failed with code {result.returncode}: {' '.join(cmd)}")
        sys.exit(result.returncode)


def main():
    experiments = [
        ("configs/diffusion_run.yaml", "4-class with alignment"),
        ("configs/diffusion_run_5class_skipalign.yaml", "5-class skip-alignment"),
        ("configs/diffusion_run_5class.yaml", "5-class with alignment"),
    ]

    for cfg, name in experiments:
        print("\n" + "=" * 70)
        print(f"Stage 3: {name}")
        print("=" * 70)
        run([
            sys.executable, "train.py",
            "--config", cfg,
            "--ecg_strategy", "diffusion",
            "--stage", "finetune_v3",
        ])

    print("\n" + "=" * 70)
    print("All remaining Diffusion stage3 experiments completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
