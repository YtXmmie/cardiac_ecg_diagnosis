"""
Minimal Streamlit interactive demo for the ECG-only cardiac diagnosis model.

Run with:
    streamlit run demo_app.py

The app expects a trained checkpoint produced by the training pipeline, e.g.:
    checkpoints_demo/final_ecg_model_contrastive.pt
"""

import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from inference.inference import ECGTransform, get_class_names, load_model, predict_from_h5


# ---------------------------------------------------------------------------
# Sidebar: configuration
# ---------------------------------------------------------------------------

st.sidebar.header("Model & Data Configuration")

strategy = st.sidebar.selectbox(
    "ECG pretraining strategy",
    options=["contrastive", "mae"],
    index=0,
    help="Must match the checkpoint file name final_ecg_model_<strategy>.pt",
)

checkpoint_dir = st.sidebar.text_input(
    "Checkpoint directory",
    value="./checkpoints_demo",
)

test_h5_path = st.sidebar.text_input(
    "Test H5 path",
    value="D:/MIMIC/test_matched_rechunked.h5",
)

device_choice = st.sidebar.selectbox(
    "Device",
    options=["cuda", "cpu"],
    index=0,
)

# Resolve the actual device (fallback to CPU if CUDA is unavailable).
device = device_choice if torch.cuda.is_available() or device_choice == "cpu" else "cpu"
if device != device_choice:
    st.sidebar.info("CUDA not available; falling back to CPU.")

# Determine the maximum sample index if the H5 file is already reachable.
max_index = None
if os.path.exists(test_h5_path):
    try:
        with h5py.File(test_h5_path, "r") as f:
            max_index = f["ecg"].shape[0] - 1
    except Exception:
        pass

sample_index = st.sidebar.number_input(
    "Sample index",
    min_value=0,
    value=0,
    step=1,
    max_value=max_index if max_index is not None else None,
)

threshold = st.sidebar.slider(
    "Positive-class probability threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
)

load_clicked = st.sidebar.button("Load model")


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

if load_clicked:
    try:
        model = load_model(checkpoint_dir, strategy, device)
        st.session_state["model"] = model
        st.session_state["loaded_checkpoint_dir"] = os.path.abspath(checkpoint_dir)
        st.session_state["loaded_strategy"] = strategy
        st.sidebar.success("Model loaded successfully.")
    except Exception as e:
        st.session_state.pop("model", None)
        st.sidebar.error(f"Failed to load model:\n\n{e}")


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------

st.title("ECG-only Cardiac Diagnosis Demo")

if "model" not in st.session_state:
    st.warning(
        "No model is loaded yet.\n\n"
        "1. Choose a strategy and checkpoint directory in the sidebar.\n"
        "2. Click **Load model**.\n\n"
        "If checkpoints are missing, train them first:\n\n"
        "```powershell\n"
        "python train.py --config configs/default.yaml --ecg_strategy contrastive --stage all\n"
        "python train.py --config configs/default.yaml --ecg_strategy mae --stage all\n"
        "```"
    )
    st.stop()

model = st.session_state["model"]
config = model.config

st.write(f"**Strategy:** {model.strategy}")
st.write(f"**Checkpoint directory:** {st.session_state.get('loaded_checkpoint_dir', '')}")
st.write(f"**Device:** {device}")

# Allow the user to re-pick the sample index in the main panel as well.
if max_index is not None:
    sample_index = st.slider(
        "Select a sample index from the test set",
        min_value=0,
        max_value=max_index,
        value=int(sample_index),
    )

# Prepare the test-time transform using parameters from the loaded config.
transform = ECGTransform(
    fs=config.get("fs", 500),
    signal_length=config.get("signal_length", 1000),
    mode="test",
)

class_names = get_class_names(config, num_classes=config.get("num_classes", 5))

# Run inference.
try:
    probs, signal = predict_from_h5(
        model,
        h5_path=test_h5_path,
        index=int(sample_index),
        device=device,
        ecg_key=config.get("ecg_key", "ecg"),
        signal_length=config.get("signal_length", 1000),
        n_leads=config.get("ecg_input_channels", 12),
        transform=transform,
    )
except Exception as e:
    st.error(f"Inference failed:\n\n{e}")
    st.stop()

# ---------------------------------------------------------------------------
# Display predictions
# ---------------------------------------------------------------------------

st.subheader("Predicted probabilities")

probs_df = pd.DataFrame({
    "Finding": class_names,
    "Probability": probs,
})
probs_df["Probability"] = probs_df["Probability"].round(4)

# Bar chart.
st.bar_chart(probs_df.set_index("Finding"))

# Table with highlighting.
def highlight_positive(row):
    """Highlight rows whose probability is above the threshold."""
    color = "background-color: #d4edda" if row["Probability"] >= threshold else ""
    return [color, color]

st.dataframe(probs_df.style.apply(highlight_positive, axis=1))

positive_findings = [name for name, p in zip(class_names, probs) if p >= threshold]
if positive_findings:
    st.markdown(
        "**Findings above threshold:** " + ", ".join(f"`{f}`" for f in positive_findings)
    )
else:
    st.markdown("**Findings above threshold:** none")

# ---------------------------------------------------------------------------
# Plot lead II
# ---------------------------------------------------------------------------

st.subheader("ECG waveform (Lead II)")

fs = config.get("fs", 500)
lead_idx = 1  # Lead II
if signal.shape[0] <= lead_idx:
    lead_idx = 0

time_axis = np.arange(signal.shape[-1]) / fs

fig, ax = plt.subplots(figsize=(10, 3))
ax.plot(time_axis, signal[lead_idx], linewidth=0.8)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude")
ax.set_title(f"Sample {int(sample_index)} — Lead {'II' if lead_idx == 1 else lead_idx + 1}")
ax.grid(True, linestyle="--", alpha=0.5)
st.pyplot(fig)
plt.close(fig)
