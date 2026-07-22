import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import torch
from inference.inference import load_model, predict_from_h5, ECGTransform
from utils.config import load_config


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = load_config("configs/demo_mae.yaml")
    transform = ECGTransform(fs=config["fs"], signal_length=config["signal_length"], mode="test")

    for strategy in ["contrastive", "mae"]:
        print(f"\nTesting {strategy}...")
        model = load_model("checkpoints_demo", strategy, device)
        probs, signal = predict_from_h5(
            model,
            "D:/MIMIC/test_matched_rechunked.h5",
            index=0,
            device=device,
            ecg_key="ecg",
            signal_length=1000,
            n_leads=12,
            transform=transform,
        )
        print("probs:", probs.round(4).tolist())
        print("signal shape:", signal.shape)


if __name__ == "__main__":
    main()
