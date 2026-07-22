"""Run evaluate.py on all four Diffusion stage3 checkpoints and summarize."""

import json
import os
import subprocess
import sys

BASE = "D:/AI_Project/cardiac_ecg_diagnosis"

EXPERIMENTS = [
    (
        "configs/diffusion_run_4class_skipalign.yaml",
        "checkpoints/diffusion_4class_skip/best_combined_diffusion_v3.pt",
        "4-class skip-alignment",
    ),
    (
        "configs/diffusion_run.yaml",
        "checkpoints/diffusion_4class_align/best_combined_diffusion_v3.pt",
        "4-class with alignment",
    ),
    (
        "configs/diffusion_run_5class_skipalign.yaml",
        "checkpoints/diffusion_5class_skip/best_combined_diffusion_v3.pt",
        "5-class skip-alignment",
    ),
    (
        "configs/diffusion_run_5class.yaml",
        "checkpoints/diffusion_5class_align/best_combined_diffusion_v3.pt",
        "5-class with alignment",
    ),
]


def run_eval(cfg, ckpt, name):
    cmd = [
        sys.executable, "evaluate.py",
        "--config", cfg,
        "--checkpoint", ckpt,
        "--ecg_strategy", "diffusion",
        "--split", "test",
        "--report",
    ]
    print("\n" + "=" * 70)
    print(f"Evaluating: {name}")
    print(f">>> {' '.join(cmd)}")
    print("=" * 70)
    result = subprocess.run(cmd, cwd=BASE, text=True, capture_output=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        print(f"Evaluation failed for {name}")
    else:
        # Rename the generic report to a per-experiment file.
        src = os.path.join(BASE, "outputs", "eval_report_test_diffusion.json")
        dst = os.path.join(BASE, "outputs", f"eval_report_test_diffusion_{name.replace(' ', '_').replace('-', '_')}.json")
        if os.path.exists(src):
            if os.path.exists(dst):
                os.remove(dst)
            os.rename(src, dst)
            print(f"Saved report: {dst}")


def main():
    for cfg, ckpt, name in EXPERIMENTS:
        run_eval(cfg, ckpt, name)

    print("\n" + "=" * 70)
    print("All evaluations completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
