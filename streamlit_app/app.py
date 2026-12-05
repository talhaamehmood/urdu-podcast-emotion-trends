"""Streamlit app for Urdu Podcast Emotion Prediction and Time Trend Analysis (Task 5)."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")

WEIGHTS_PATH = Path(__file__).parent / "artifacts" / "best_emotion_model.pt"


class ClassifierMLP(nn.Module):
    """Compact MLP classifier matching the trained checkpoint."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@st.cache_resource(show_spinner="Loading text encoder and emotion classifier...")
def load_models(weights_path: str):
    """Load checkpoint, classifier, tokenizer, and transformer encoder once."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    encoder_name = ckpt["encoder_name"]
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()

    classifier = ClassifierMLP(ckpt["input_dim"], ckpt["num_classes"])
    classifier.load_state_dict(ckpt["state_dict"])
    classifier.eval()
    return ckpt, tokenizer, encoder, classifier


def pool_hidden(last_hidden: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "cls":
        return last_hidden[:, 0, :]
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def predict_episode(df: pd.DataFrame, ckpt, tokenizer, encoder, classifier, batch_size: int = 16):
    """Encode transcripts in batches on CPU with a progress bar and predict emotions."""
    texts = df["transcript"].fillna("").astype(str).tolist()
    n = len(texts)
    progress = st.progress(0.0, text="Encoding clips and predicting emotions...")
    all_probs = []

    feat_mean = ckpt["feat_mean"]
    feat_std = ckpt["feat_std"]
    pooling = ckpt.get("pooling", "mean")

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            out = encoder(**enc)
            pooled = pool_hidden(out.last_hidden_state, enc["attention_mask"], pooling).numpy()
            normed = (pooled - feat_mean) / feat_std
            logits = classifier(torch.tensor(normed, dtype=torch.float32))
            probs = F.softmax(logits, dim=-1).numpy()
            all_probs.append(probs)
            progress.progress(min((start + len(batch)) / max(n, 1), 1.0))

    progress.empty()
    probs_arr = np.vstack(all_probs)
    pred_idx = probs_arr.argmax(axis=1)
    classes = ckpt["classes"]
    pred_labels = [classes[i] for i in pred_idx]
    confidences = probs_arr.max(axis=1)
    return pred_labels, confidences


def main():
    st.title("Urdu Podcast Emotion & Time-Trend Analyzer")
    st.write(
        "Upload a transcribed podcast episode CSV containing at least **`start_s`** and **`transcript`** columns."
    )

    if not WEIGHTS_PATH.exists():
        st.error(
            f"Trained model weights not found at `{WEIGHTS_PATH}`. "
            "Run `phase2_experiments.ipynb` first to export `artifacts/best_emotion_model.pt`."
        )
        st.stop()

    ckpt, tokenizer, encoder, classifier = load_models(str(WEIGHTS_PATH))
    st.caption(
        f"Loaded model: `{ckpt.get('model_label', 'MLP')}` | Encoder: `{ckpt['encoder_name']}` ({ckpt.get('pooling', 'mean')} pooling)"
    )

    uploaded = st.file_uploader("Upload Episode CSV", type=["csv"])
    if uploaded is None:
        st.info("Waiting for CSV upload...")
        st.stop()

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        st.stop()

    required_cols = ["start_s", "transcript"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(
            f"Missing required column(s): **{', '.join(missing)}**. "
            "Your CSV must include both `start_s` (seconds from episode start) and `transcript`."
        )
        st.stop()

    if df.empty:
        st.error("The uploaded CSV has 0 rows.")
        st.stop()

    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    if df["start_s"].isna().any():
        st.error("Column `start_s` contains non-numeric or missing values.")
        st.stop()

    df = df.sort_values("start_s").reset_index(drop=True)

    t0 = time.perf_counter()
    preds, confs = predict_episode(df, ckpt, tokenizer, encoder, classifier)
    elapsed = time.perf_counter() - t0

    df["predicted_emotion"] = preds
    df["confidence"] = np.round(confs, 4)
    df["bin_min"] = (df["start_s"] // 300).astype(int) * 5

    st.success(f"Processed {len(df)} clips in {elapsed:.1f} seconds on CPU.")

    # 1. Predicted Table + CSV Download
    st.subheader("1. Predicted Clip Emotions")
    display_cols = [c for c in ["segment_id", "speaker", "start_s", "transcript", "predicted_emotion", "confidence"] if c in df.columns]
    st.dataframe(df[display_cols], use_container_width=True, height=300)

    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Download Predictions as CSV",
        data=csv_bytes,
        file_name="predicted_emotions.csv",
        mime="text/csv",
    )

    # 2. 5-Minute Bin Emotion Trends
    st.subheader("2. Emotion Trends Over the Podcast (5-Minute Bins)")
    bin_counts = df.groupby(["bin_min", "predicted_emotion"]).size().unstack(fill_value=0)
    bin_shares = bin_counts.div(bin_counts.sum(axis=1), axis=0)

    fig1, ax1 = plt.subplots(figsize=(10, 4))
    bin_shares.plot(kind="line", marker="o", ax=ax1)
    ax1.set_xlabel("Podcast Time (5-minute bin start)")
    ax1.set_ylabel("Share of Clips")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Emotion Share Across 5-Minute Bins")
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    st.pyplot(fig1)

    # 3. Per-Clip Emotion Timeline
    st.subheader("3. Per-Clip Emotion Timeline")
    unique_emos = sorted(df["predicted_emotion"].unique())
    emo_to_y = {e: i for i, e in enumerate(unique_emos)}
    df["emo_idx"] = df["predicted_emotion"].map(emo_to_y)

    fig2, ax2 = plt.subplots(figsize=(11, 3.8))
    scatter = ax2.scatter(
        df["start_s"] / 60.0,
        df["emo_idx"],
        c=df["emo_idx"],
        cmap="tab20",
        s=45,
        alpha=0.9,
    )
    ax2.set_yticks(list(emo_to_y.values()))
    ax2.set_yticklabels(list(emo_to_y.keys()))
    ax2.set_xlabel("Time in Episode (minutes)")
    ax2.set_ylabel("Predicted Emotion")
    ax2.set_title("Per-Clip Emotion Timeline")
    ax2.grid(axis="x", alpha=0.3)
    st.pyplot(fig2)


if __name__ == "__main__":
    main()
