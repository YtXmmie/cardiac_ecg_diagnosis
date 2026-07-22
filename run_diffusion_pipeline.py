"""Autonomous pipeline for the Diffusion ECG strategy experiments.

This script waits for the currently-running stage1 diffusion pretraining job to
finish, then runs stage2 alignment once, and runs all four stage3 fine-tuning
variants:

  1. 4-class (Edema removed) skip alignment  (main experiment)
  2. 4-class with alignment                  (main ablation)
  3. 5-class skip alignment                  (comparison ablation)
  4. 5-class with alignment                  (comparison baseline)

Stage1 diffusion pretraining (20 epochs total) must be started separately; this
pipeline only orchestrates the downstream stages so they run without manual
intervention.

Usage:
    python run_diffusion_pipeline.py --wait-pid <PID of stage1 train.py>

If --wait-pid is omitted, the script falls back to waiting until the encoder
checkpoint file stops changing.
"""

import argparse
import os
import subprocess
import sys
import time

BASE = "D:/AI_Project/cardiac_ecg_diagnosis"
ENCODER_CKPT = os.path.join(BASE, "checkpoints", "ecg_encoder_diffusion.pt")
RESUME_CKPT = os.path.join(BASE, "checkpoints", "ecg_diffusion_resume.pt")


def run(cmd):
    print("\n" + "=" * 70)
    print(f">>> {' '.join(cmd)}")
    print("=" * 70)
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        print(f"\nCommand failed with code {result.returncode}: {' '.join(cmd)}")
        sys.exit(result.returncode)


def process_exists(pid):
    """Return True if a process with the given PID is still running."""
    if sys.platform == "win32":
        # tasklist returns 0 if the PID is found, 1 otherwise.
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
        )
        return str(pid) in result.stdout
    else:
        result = subprocess.run(["ps", "-p", str(pid)], capture_output=True)
        return result.returncode == 0


def wait_for_stage1_pid(pid, timeout_hours=3, poll_seconds=30):
    """Poll until the stage1 train.py process with the given PID exits."""
    print(f"Waiting for stage1 process PID {pid} to finish...")
    start = time.time()
    while process_exists(pid):
        elapsed = (time.time() - start) / 3600
        if elapsed > timeout_hours:
            print(f"Timeout after {timeout_hours} hours waiting for stage1 PID {pid}")
            sys.exit(1)
        print(f"  ... stage1 PID {pid} still running ({elapsed:.1f}h elapsed)")
        time.sleep(poll_seconds)
    print(f"Stage1 process PID {pid} has finished.")


def wait_for_stage1_checkpoint(timeout_hours=3, poll_seconds=30):
    """Fallback: poll until the encoder checkpoint file stops changing."""
    print("Waiting for the currently-running stage1 diffusion pretraining to finish...")
    start = time.time()
    while True:
        # New code writes a full resume checkpoint; old code writes the encoder
        # checkpoint only. Accept either as the completion signal.
        if os.path.exists(RESUME_CKPT):
            print(f"Found full resume checkpoint: {RESUME_CKPT}")
            return
        if os.path.exists(ENCODER_CKPT):
            size1 = os.path.getsize(ENCODER_CKPT)
            time.sleep(10)
            size2 = os.path.getsize(ENCODER_CKPT)
            if size1 == size2 and size1 > 0:
                print(f"Found completed encoder checkpoint: {ENCODER_CKPT}")
                return
        elapsed = (time.time() - start) / 3600
        if elapsed > timeout_hours:
            print(f"Timeout after {timeout_hours} hours waiting for stage1")
            sys.exit(1)
        print(f"  ... still waiting ({elapsed:.1f}h elapsed)")
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int, default=None,
                        help="PID of the stage1 train.py process to wait for")
    args = parser.parse_args()

    if args.wait_pid:
        wait_for_stage1_pid(args.wait_pid)
    else:
        wait_for_stage1_checkpoint()

    # Stage2 alignment is shared by 4-class and 5-class downstream tasks
    # because it only aligns ECG and CXR representations.
    run([
        sys.executable, "train.py",
        "--config", "configs/diffusion_run_5class.yaml",
        "--ecg_strategy", "diffusion",
        "--stage", "align",
    ])

    # Stage3 fine-tuning experiments, in priority order.
    experiments = [
        ("configs/diffusion_run_4class_skipalign.yaml", "4-class skip-alignment"),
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
    print("All Diffusion strategy experiments completed.")
    print("=" * 70)


if __name__ == "__main__":
    main()
