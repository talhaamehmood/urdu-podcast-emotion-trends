"""Generates the complete, reproducible Phase 2 Colab/Kaggle notebook."""

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = []

    # ------------------------------------------------------------------
    # Title & Hypothesis
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
# Deep Learning Course Project — Phase 2: Emotion, Genre, and Time Trends in Urdu Podcasts

**Dataset:** 4 annotated Urdu podcast episodes (712 clips total) with `human_transcript`, `audio_features`, `llm_label` (Qwen), `human_label`, and `genre`.

> **Dataset Transparency Note:** The Phase 2 CSV files provided for our group contain `human_transcript` without a separate raw Whisper `transcript` column. Therefore, Task 1 focuses on comparing multiple multilingual encoders (`xlm-roberta-base`, `bert-base-multilingual-cased`, `Word2Vec`), pooling strategies (`mean` vs `[CLS]`), and text-only vs. text + `audio_features` representations, while explicitly documenting the absence of raw `transcript`.

### Main Hypothesis (Section 5.3)
Because Urdu podcast emotions are heavily imbalanced (77.4% `neutral` in human labels and 88.3% `neutral` in Qwen labels) and subtle paralinguistic emotions (`sarcastic`, `sympathetic`, `hopeful`, `excited`, `contempt`) are frequently collapsed into `neutral` by Qwen:
1. **Training with a from-scratch Class-Balanced Sampler and Focal Loss ($\\gamma = 2.0$) on `xlm-roberta-base` mean-pooled embeddings** will substantially outperform standard Cross-Entropy on **Macro-F1** and **Unweighted Average Recall (UAR)**, particularly on rare emotions.
2. Models trained on **human labels** will significantly outperform models trained on **Qwen (`llm_label`) weak labels** when evaluated on held-out human-labeled episodes, and fusing `audio_features` text summaries will further aid tone-dependent emotions.
"""
        )
    )

    # ------------------------------------------------------------------
    # Setup & Imports
    # ------------------------------------------------------------------
    cells.append(
        code(
            """
# Install required packages if running in a fresh Colab/Kaggle environment
import importlib.util
import subprocess
import sys

def ensure_pkg(pkg_name, pip_name=None):
    if importlib.util.find_spec(pkg_name) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg_name])

ensure_pkg("transformers")
ensure_pkg("gensim")
ensure_pkg("scipy")
ensure_pkg("seaborn")
"""
        )
    )

    cells.append(
        code(
            """
import glob
import json
import os
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models import Word2Vec
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore")

SEEDS = [42, 123, 777]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()

CACHE_DIR = Path("cache")
FIG_DIR = Path("figures")
ARTIFACT_DIR = Path("artifacts")
for d in (CACHE_DIR, FIG_DIR, ARTIFACT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    \"\"\"Fix all RNG seeds for reproducibility.\"\"\"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(42)
print(f"Running on device={DEVICE}, fp16={USE_FP16}")
"""
        )
    )

    # ------------------------------------------------------------------
    # Data Loading & Cleaning
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 1. Data Loading, Cleaning, and Episode-Independent Splitting
- **Emotion normalization:** Qwen uses `happiness` and `sadness`, whereas human labels use `happy` and `sad`. We normalize `llm_label` to match human names (`happiness -> happy`, `sadness -> sad`). Four clips have missing (`NaN`) `llm_label` values and are excluded when training on Qwen targets, while all 712 clips are retained for human-label evaluation.
- **Genre normalization:** The raw `genre` column contains 38 inconsistent clip-level strings (mixed casing and fine-grained tags, several appearing in only 1 episode). We map them into **6 canonical multi-episode genres** so every genre appears in at least 2 episodes for valid episode-independent splits.
- **Episode-independent evaluation:** With 4 complete episodes, we use **4-fold Leave-One-Episode-Out (LOEO)** cross-validation so clips from the same episode never appear in both train and test sets.
"""
        )
    )

    cells.append(
        code(
            """
def locate_csv_files() -> list[str]:
    \"\"\"Find the 4 project CSV files in current directory, ./data, or /kaggle/input without duplicates.\"\"\"
    patterns = ["*.csv", "data/*.csv", "/kaggle/input/**/*.csv", "/content/*.csv"]
    found = []
    for pat in patterns:
        found.extend(glob.glob(pat, recursive=True))
    # Deduplicate by resolved realpath AND basename so Colab's /content/*.csv and *.csv never double-load
    by_name = {}
    for p in sorted(found):
        base = os.path.basename(p)
        if any(k in base for k in ("0317_", "0319_", "0320_", "0342_")):
            by_name.setdefault(base, os.path.realpath(p))
    episode_csvs = [by_name[k] for k in sorted(by_name)]
    if not episode_csvs:
        raise FileNotFoundError(
            "Could not find the 4 episode CSV files (0317_*, 0319_*, 0320_*, 0342_*). "
            "Upload them to the notebook working directory."
        )
    return episode_csvs


LLM_TO_HUMAN_EMOTION = {
    "happiness": "happy",
    "sadness": "sad",
}

# Maps 11/12 human emotion classes into the 7-class Ekman+Neutral set used by Qwen
HUMAN_TO_7CLASS = {
    "neutral": "neutral",
    "anger": "anger",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "disgust": "disgust",
    "fear": "fear",
    "excited": "happy",
    "hopeful": "happy",
    "sympathetic": "sad",
    "contempt": "disgust",
    "sarcastic": "anger",
}

GENRE_MAP = {
    "Politics": "Politics & Law",
    "politics & law": "Politics & Law",
    "law": "Politics & Law",
    "Governance": "Politics & Law",
    "Debate": "Politics & Law",
    "Security": "Politics & Law",
    "Crime": "Politics & Law",
    "current affairs": "Current Affairs & Social",
    "Current Affairs": "Current Affairs & Social",
    "social issues": "Current Affairs & Social",
    "Social Issues": "Current Affairs & Social",
    "social commentary": "Current Affairs & Social",
    "Commentary": "Current Affairs & Social",
    "Education": "Current Affairs & Social",
    "Mental Health": "Current Affairs & Social",
    "Business": "Business & Tech",
    "Economy": "Business & Tech",
    "Workplace": "Business & Tech",
    "Career": "Business & Tech",
    "automotive": "Business & Tech",
    "Technology": "Business & Tech",
    "Infrastructure": "Business & Tech",
    "banter & lifestyle": "Lifestyle & Personal",
    "personal story": "Lifestyle & Personal",
    "biography": "Lifestyle & Personal",
    "Biography": "Lifestyle & Personal",
    "lifestyle": "Lifestyle & Personal",
    "Lifestyle": "Lifestyle & Personal",
    "social media": "Media & Podcast",
    "media": "Media & Podcast",
    "Media": "Media & Podcast",
    "Interview": "Media & Podcast",
    "Podcast": "Media & Podcast",
    "podcast intro": "Media & Podcast",
    "podcast outro": "Media & Podcast",
    "Religion": "Religion & Philosophy",
    "religion & ethics": "Religion & Philosophy",
    "Philosophy": "Religion & Philosophy",
}

csv_files = locate_csv_files()
print(f"Loaded {len(csv_files)} CSV files:")
for f in csv_files:
    print(" -", f)

df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
df = df.drop_duplicates(subset=["episode", "segment_id"]).reset_index(drop=True)
df["episode_short"] = df["episode"].str.slice(0, 12)
df["text"] = df["human_transcript"].fillna("").astype(str).str.strip()
df["audio_text"] = df["audio_features"].fillna("").astype(str).str.strip()
df["text_with_audio"] = df["text"] + " [AUDIO] " + df["audio_text"]

df["human_label"] = df["human_label"].astype(str).str.strip().str.lower()
df["llm_label_clean"] = (
    df["llm_label"]
    .replace(LLM_TO_HUMAN_EMOTION)
    .apply(lambda x: str(x).strip().lower() if pd.notna(x) else np.nan)
)
df["human_label_7"] = df["human_label"].map(HUMAN_TO_7CLASS)
df["llm_label_7"] = df["llm_label_clean"].map(
    lambda x: HUMAN_TO_7CLASS.get(x, np.nan) if pd.notna(x) else np.nan
)
df["clean_genre"] = df["genre"].map(GENRE_MAP)
assert df["clean_genre"].isna().sum() == 0, "Found unmapped genre strings!"

df = df.sort_values(["episode", "start_s", "segment_id"]).reset_index(drop=True)

print("\\nDataset shape:", df.shape)
print("Episodes:", df["episode_short"].value_counts().to_dict())
print("Human emotions (11 present):", df["human_label"].value_counts().to_dict())
print("Qwen emotions (normalized):", df["llm_label_clean"].value_counts(dropna=False).to_dict())
print("\\nClean genre x episode crosstab:")
display(pd.crosstab(df["clean_genre"], df["episode_short"], margins=True))
"""
        )
    )

    # ------------------------------------------------------------------
    # Task 1: Text Embeddings & Autoencoder Visualization
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 2. Task 1: Multilingual Text Embeddings, Pooling, and Autoencoder Visualization (12 Marks)

We extract and cache embeddings to `cache/` using **three encoders**:
1. **`xlm-roberta-base`** (base-size multilingual transformer, `fp16` on GPU) with **mean pooling**.
2. **`xlm-roberta-base`** with **`[CLS]` pooling** (to evaluate pooling impact).
3. **`bert-base-multilingual-cased`** (base-size multilingual BERT, `fp16` on GPU, mean pooling).
4. **`Word2Vec`** (100-dim skip-gram embeddings trained on the podcast Urdu corpus via `gensim`, mean-pooled per clip) as a classical non-contextual baseline.
5. **`xlm-roberta-base` on `text + audio_features`** to test whether appending acoustic descriptions helps downstream classification.
"""
        )
    )

    cells.append(
        code(
            """
def pool_embeddings(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor, pooling: str) -> torch.Tensor:
    \"\"\"Pool token embeddings into fixed-size clip representations.\"\"\"
    if pooling == "cls":
        return last_hidden_state[:, 0, :]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state.float() * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts
    raise ValueError(f"Unknown pooling: {pooling}")


def get_hf_embeddings(
    texts: list[str],
    model_name: str,
    cache_name: str,
    pooling: str = "mean",
    batch_size: int = 32,
    max_length: int = 256,
) -> np.ndarray:
    \"\"\"Compute or load cached HuggingFace transformer embeddings in fp16 on GPU.\"\"\"
    cache_path = CACHE_DIR / f"{cache_name}.npy"
    if cache_path.exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            print(f"Loaded cached embeddings: {cache_path} {emb.shape}")
            return emb

    print(f"Extracting {model_name} ({pooling} pooling) -> {cache_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if USE_FP16 else torch.float32
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(DEVICE)
    model.eval()

    all_embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(DEVICE)
            outputs = model(**enc)
            pooled = pool_embeddings(outputs.last_hidden_state, enc["attention_mask"], pooling)
            all_embs.append(pooled.cpu().numpy().astype(np.float32))

    embs = np.vstack(all_embs)
    np.save(cache_path, embs)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Saved {cache_path} {embs.shape}")
    return embs


def get_word2vec_embeddings(texts: list[str], cache_name: str = "w2v_mean", vector_size: int = 100) -> np.ndarray:
    \"\"\"Train Word2Vec on tokenized Urdu transcripts and average word vectors per clip.\"\"\"
    cache_path = CACHE_DIR / f"{cache_name}.npy"
    if cache_path.exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            print(f"Loaded cached Word2Vec embeddings: {cache_path} {emb.shape}")
            return emb

    tokenized = [t.split() for t in texts]
    w2v = Word2Vec(
        sentences=tokenized,
        vector_size=vector_size,
        window=5,
        min_count=1,
        sg=1,
        epochs=30,
        seed=42,
        workers=1,
    )
    embs = np.zeros((len(tokenized), vector_size), dtype=np.float32)
    for idx, tokens in enumerate(tokenized):
        vecs = [w2v.wv[w] for w in tokens if w in w2v.wv]
        if vecs:
            embs[idx] = np.mean(vecs, axis=0)
    np.save(cache_path, embs)
    print(f"Saved {cache_path} {embs.shape}")
    return embs


texts = df["text"].tolist()
texts_with_audio = df["text_with_audio"].tolist()

EMB = {
    "xlmr_mean": get_hf_embeddings(texts, "xlm-roberta-base", "xlmr_mean", pooling="mean"),
    "xlmr_cls": get_hf_embeddings(texts, "xlm-roberta-base", "xlmr_cls", pooling="cls"),
    "mbert_mean": get_hf_embeddings(texts, "bert-base-multilingual-cased", "mbert_mean", pooling="mean"),
    "w2v_mean": get_word2vec_embeddings(texts, "w2v_mean", vector_size=100),
    "xlmr_audio_mean": get_hf_embeddings(
        texts_with_audio, "xlm-roberta-base", "xlmr_audio_mean", pooling="mean"
    ),
}
"""
        )
    )

    cells.append(
        code(
            """
class EmbeddingAutoencoder(nn.Module):
    \"\"\"Symmetric MLP Autoencoder projecting embeddings to a 2D bottleneck for visualization.\"\"\"

    def __init__(self, input_dim: int, hidden_dim: int = 128, latent_dim: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


def fit_autoencoder_2d(embs: np.ndarray, epochs: int = 150, lr: float = 1e-3, seed: int = 42):
    \"\"\"Standardize embeddings, fit an Autoencoder, and return 2D latent projections + final MSE.\"\"\"
    set_seed(seed)
    mean = embs.mean(axis=0, keepdims=True)
    std = embs.std(axis=0, keepdims=True) + 1e-6
    x_norm = (embs - mean) / std
    x_t = torch.tensor(x_norm, dtype=torch.float32, device=DEVICE)

    model = EmbeddingAutoencoder(x_norm.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        recon, _ = model(x_t)
        loss = F.mse_loss(recon, x_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        recon, z = model(x_t)
        final_mse = F.mse_loss(recon, x_t).item()
    return z.cpu().numpy(), final_mse


ae_results = {}
for key in ("xlmr_mean", "mbert_mean", "w2v_mean"):
    z2d, mse = fit_autoencoder_2d(EMB[key])
    ae_results[key] = (z2d, mse)
    print(f"Autoencoder [{key}] -> Reconstruction MSE: {mse:.4f}")

# Plot 2D projections colored by Human Emotion, Qwen Emotion, and Clean Genre
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for col_idx, key in enumerate(("xlmr_mean", "mbert_mean", "w2v_mean")):
    z2d, mse = ae_results[key]
    # Top row: Human Emotion
    ax_top = axes[0, col_idx]
    sns.scatterplot(
        x=z2d[:, 0], y=z2d[:, 1], hue=df["human_label"], palette="tab20", s=24, alpha=0.8, ax=ax_top, legend=(col_idx == 2)
    )
    ax_top.set_title(f"{key} (MSE={mse:.3f}) — Human Emotion")
    ax_top.set_xlabel("Latent Dim 1")
    ax_top.set_ylabel("Latent Dim 2")
    if col_idx == 2:
        ax_top.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    # Bottom row: Clean Genre
    ax_bot = axes[1, col_idx]
    sns.scatterplot(
        x=z2d[:, 0], y=z2d[:, 1], hue=df["clean_genre"], palette="Set2", s=24, alpha=0.8, ax=ax_bot, legend=(col_idx == 2)
    )
    ax_bot.set_title(f"{key} — Normalized Genre")
    ax_bot.set_xlabel("Latent Dim 1")
    ax_bot.set_ylabel("Latent Dim 2")
    if col_idx == 2:
        ax_bot.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig(FIG_DIR / "task1_autoencoder_2d.png", dpi=200, bbox_inches="tight")
plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # Shared Modeling & LOEO Evaluation Utilities
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 3. Shared Evaluation Utilities & From-Scratch Imbalance Components (Advanced Component)

We implement our **Advanced Component (Imbalance-Robust Training)** completely from scratch in PyTorch:
- **`FocalLoss`:** Down-weights well-classified `neutral` examples via $(1 - p_t)^\\gamma$ with optional inverse-frequency class weights $\\alpha_c$.
- **`ClassBalancedSampler`:** Custom `torch.utils.data.Sampler` computing per-sample weights $w_i \\propto 1 / n_{y_i}^\\beta$ so minority emotions appear frequently in every mini-batch.
- **Episode-Independent LOEO Protocol:** For every model and every seed in `[42, 123, 777]`, we train on 3 episodes and predict on the 1 held-out episode, then compute **Macro-F1** and **UAR** on the concatenated out-of-fold predictions against **human ground truth** (reporting `mean ± std` across seeds).
"""
        )
    )

    cells.append(
        code(
            """
class VectorDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class ClassBalancedSampler(Sampler):
    \"\"\"From-scratch class-balanced sampler weighting samples by 1 / count(class)^beta.\"\"\"

    def __init__(self, labels: np.ndarray, beta: float = 0.7, seed: int = 42):
        self.labels = np.asarray(labels)
        self.num_samples = len(self.labels)
        classes, counts = np.unique(self.labels, return_counts=True)
        class_weight = {c: 1.0 / (cnt ** beta) for c, cnt in zip(classes, counts)}
        weights = np.array([class_weight[y] for y in self.labels], dtype=np.float64)
        self.weights = torch.tensor(weights / weights.sum(), dtype=torch.double)
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        indices = torch.multinomial(
            self.weights, self.num_samples, replacement=True, generator=self.generator
        )
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples


class FocalLoss(nn.Module):
    \"\"\"From-scratch multi-class Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t).\"\"\"

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt).pow(self.gamma)
        if self.alpha is not None:
            at = self.alpha.to(logits.device).gather(0, targets)
            focal_weight = focal_weight * at
        return (-focal_weight * log_pt).mean()


class ClassifierMLP(nn.Module):
    \"\"\"Compact MLP classifier trained on frozen text embeddings.\"\"\"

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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> dict:
    \"\"\"Return Macro-F1 and Unweighted Average Recall (UAR).\"\"\"
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "uar": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }


def run_loeo_logreg(
    X: np.ndarray,
    y_train_src: np.ndarray,
    y_eval_human: np.ndarray,
    episodes: np.ndarray,
    valid_train_mask: np.ndarray,
    class_names: list[str],
    class_weight: str | None = "balanced",
    seed: int = 42,
):
    \"\"\"Run 4-fold Leave-One-Episode-Out Logistic Regression, always evaluating on human labels.\"\"\"
    n_classes = len(class_names)
    oof_probs = np.zeros((len(y_eval_human), n_classes), dtype=np.float32)

    for ep in np.unique(episodes):
        test_mask = episodes == ep
        train_mask = (~test_mask) & valid_train_mask

        # Standardize features strictly inside training fold
        mu = X[train_mask].mean(axis=0, keepdims=True)
        sd = X[train_mask].std(axis=0, keepdims=True) + 1e-6
        X_tr = (X[train_mask] - mu) / sd
        X_te = (X[test_mask] - mu) / sd
        y_tr = y_train_src[train_mask].astype(int)

        clf = LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            random_state=seed,
            C=1.0,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        for col_i, cls_idx in enumerate(clf.classes_):
            oof_probs[test_mask, int(cls_idx)] = probs[:, col_i]

    oof_preds = oof_probs.argmax(axis=1)
    metrics = compute_metrics(y_eval_human, oof_preds, labels=list(range(n_classes)))
    return metrics, oof_preds, oof_probs


def run_loeo_mlp(
    X: np.ndarray,
    y_train_src: np.ndarray,
    y_eval_human: np.ndarray,
    episodes: np.ndarray,
    valid_train_mask: np.ndarray,
    class_names: list[str],
    use_focal: bool = False,
    use_sampler: bool = False,
    focal_gamma: float = 2.0,
    sampler_beta: float = 0.7,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
):
    \"\"\"Run 4-fold LOEO PyTorch MLP with optional Focal Loss and Class-Balanced Sampler.\"\"\"
    set_seed(seed)
    n_classes = len(class_names)
    oof_probs = np.zeros((len(y_eval_human), n_classes), dtype=np.float32)

    for ep in np.unique(episodes):
        test_mask = episodes == ep
        train_mask = (~test_mask) & valid_train_mask

        mu = X[train_mask].mean(axis=0, keepdims=True)
        sd = X[train_mask].std(axis=0, keepdims=True) + 1e-6
        X_tr = (X[train_mask] - mu) / sd
        X_te = (X[test_mask] - mu) / sd
        y_tr = y_train_src[train_mask].astype(int)

        train_ds = VectorDataset(X_tr, y_tr)
        if use_sampler:
            sampler = ClassBalancedSampler(y_tr, beta=sampler_beta, seed=seed)
            train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
        else:
            g = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

        model = ClassifierMLP(X.shape[1], n_classes).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

        if use_focal:
            counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
            alpha_vals = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
            if alpha_vals.sum() > 0:
                alpha_vals = alpha_vals / alpha_vals.mean()
            criterion = FocalLoss(gamma=focal_gamma, alpha=torch.tensor(alpha_vals, dtype=torch.float32))
        else:
            criterion = nn.CrossEntropyLoss()

        model.train()
        for _ in range(epochs):
            for bx, by in train_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            te_logits = model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE))
            te_probs = F.softmax(te_logits, dim=-1).cpu().numpy()
            oof_probs[test_mask] = te_probs

    oof_preds = oof_probs.argmax(axis=1)
    metrics = compute_metrics(y_eval_human, oof_preds, labels=list(range(n_classes)))
    return metrics, oof_preds, oof_probs


def summarize_seeds(run_fn, rare_indices: list[int] | None = None, **kwargs):
    \"\"\"Run an experiment across SEEDS=[42,123,777] and return mean±std metrics + seed-42 predictions.\"\"\"
    f1s, uars, rare_f1s = [], [], []
    ref_preds, ref_probs = None, None
    y_eval = kwargs["y_eval_human"]
    for i, s in enumerate(SEEDS):
        m, preds, probs = run_fn(seed=s, **kwargs)
        f1s.append(m["macro_f1"])
        uars.append(m["uar"])
        if rare_indices:
            rf1 = f1_score(y_eval, preds, labels=rare_indices, average="macro", zero_division=0)
            rare_f1s.append(float(rf1))
        if i == 0:
            ref_preds, ref_probs = preds, probs
    out = {
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "uar_mean": float(np.mean(uars)),
        "uar_std": float(np.std(uars)),
        "ref_preds": ref_preds,
        "ref_probs": ref_probs,
    }
    if rare_indices:
        out["rare_f1_mean"] = float(np.mean(rare_f1s))
        out["rare_f1_std"] = float(np.std(rare_f1s))
    return out
"""
        )
    )

    # ------------------------------------------------------------------
    # Task 2: Emotion Classification & Qwen-Human Agreement Analysis
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 4. Task 2: Emotion Classification & Qwen vs. Human Agreement (16 Marks)

1. Compute **Cohen's kappa ($\\kappa$)** and confusion matrix between Qwen (`llm_label`) and Human (`human_label`) labels, and identify which emotions Qwen misses.
2. Run **Logistic Regression** and **PyTorch MLP** (and ablations across encoders, pooling, `audio_features`, and Focal Loss + Class-Balanced Sampler) trained separately on **Qwen labels** and **Human labels**, evaluated on held-out **human labels** across 3 seeds (`mean ± std`).
3. Compare the **full 11-class** human emotion space against the **7-class** setting used by Qwen.
"""
        )
    )

    cells.append(
        code(
            """
# 4.1 Qwen vs. Human Agreement Analysis
agree_df = df.dropna(subset=["llm_label_clean"]).copy()
all_emotions_present = sorted(df["human_label"].unique())
all_union_emotions = sorted(set(agree_df["human_label"]).union(set(agree_df["llm_label_clean"])))

kappa_full = cohen_kappa_score(agree_df["human_label"], agree_df["llm_label_clean"])
kappa_7 = cohen_kappa_score(agree_df["human_label_7"], agree_df["llm_label_7"])
print(f"Qwen vs. Human Cohen's Kappa (exact normalized labels, n={len(agree_df)}): {kappa_full:.4f}")
print(f"Qwen vs. Human Cohen's Kappa (mapped 7-class space, n={len(agree_df)}):  {kappa_7:.4f}")

# Report which emotions Qwen completely misses or severely under-predicts
qwen_counts = agree_df["llm_label_clean"].value_counts()
human_counts = agree_df["human_label"].value_counts()
comp_df = pd.DataFrame({"human_count": human_counts, "qwen_count": qwen_counts}).fillna(0).astype(int)
comp_df["qwen_recall_on_human"] = [
    recall_score(agree_df["human_label"] == emo, agree_df["llm_label_clean"] == emo, zero_division=0)
    for emo in comp_df.index
]
display(comp_df.sort_values("human_count", ascending=False))

# Plot Qwen vs. Human confusion matrix
cm_agree = confusion_matrix(agree_df["human_label"], agree_df["llm_label_clean"], labels=all_union_emotions)
plt.figure(figsize=(10, 8))
sns.heatmap(cm_agree, annot=True, fmt="d", cmap="Blues", xticklabels=all_union_emotions, yticklabels=all_union_emotions)
plt.xlabel("Qwen Predicted Label (llm_label)")
plt.ylabel("Human Ground-Truth Label (human_label)")
plt.title(f"Qwen vs. Human Agreement Confusion Matrix (Kappa = {kappa_full:.3f})")
plt.tight_layout()
plt.savefig(FIG_DIR / "task2_qwen_human_agreement_cm.png", dpi=200)
plt.show()
"""
        )
    )

    cells.append(
        code(
            """
# 4.2 Emotion Classification: 11-Class Full Setting (Human vs Qwen Training, 3 Seeds)
le_emo = LabelEncoder().fit(sorted(df["human_label"].unique()))
emo_classes = [str(c) for c in le_emo.classes_]
y_human_11 = le_emo.transform(df["human_label"])

# Map Qwen labels into human LabelEncoder indices (disgust->-1 if not in human_label, masked from training)
llm_valid_mask = df["llm_label_clean"].isin(le_emo.classes_).values
y_qwen_11 = np.full(len(df), -1, dtype=int)
y_qwen_11[llm_valid_mask] = le_emo.transform(df.loc[llm_valid_mask, "llm_label_clean"])
human_valid_mask = np.ones(len(df), dtype=bool)
episodes = df["episode"].values

# Rare emotions: classes with < 35 clips in dataset (excludes neutral=551, anger=46)
rare_emotions = [c for c in emo_classes if (df["human_label"] == c).sum() < 35]
rare_indices = [emo_classes.index(c) for c in rare_emotions]
print("Emotion classes (11):", emo_classes)
print("Rare emotion classes (<35 clips):", rare_emotions)

experiments = [
    ("LogReg (xlmr_mean, balanced)", "xlmr_mean", "logreg", {"class_weight": "balanced"}),
    ("LogReg (xlmr_mean, unweighted)", "xlmr_mean", "logreg", {"class_weight": None}),
    ("MLP-CE (xlmr_mean) [Baseline]", "xlmr_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP-CE (xlmr_cls) [Ablation: CLS]", "xlmr_cls", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP-CE (mbert_mean) [Ablation: mBERT]", "mbert_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP-CE (w2v_mean) [Ablation: Word2Vec]", "w2v_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP-CE (xlmr+audio) [Ablation: +Audio]", "xlmr_audio_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP + BalancedSampler [Ablation]", "xlmr_mean", "mlp", {"use_focal": False, "use_sampler": True}),
    ("MLP + FocalLoss [Ablation]", "xlmr_mean", "mlp", {"use_focal": True, "use_sampler": False}),
    ("MLP + FocalLoss + BalancedSampler [Ours]", "xlmr_mean", "mlp", {"use_focal": True, "use_sampler": True}),
]

rows_11 = []
saved_runs = {}

for exp_name, emb_key, kind, params in experiments:
    X_cur = EMB[emb_key]
    fn = run_loeo_logreg if kind == "logreg" else run_loeo_mlp

    res_h = summarize_seeds(
        fn,
        rare_indices=rare_indices,
        X=X_cur,
        y_train_src=y_human_11,
        y_eval_human=y_human_11,
        episodes=episodes,
        valid_train_mask=human_valid_mask,
        class_names=emo_classes,
        **params,
    )
    res_q = summarize_seeds(
        fn,
        rare_indices=rare_indices,
        X=X_cur,
        y_train_src=y_qwen_11,
        y_eval_human=y_human_11,
        episodes=episodes,
        valid_train_mask=llm_valid_mask,
        class_names=emo_classes,
        **params,
    )
    saved_runs[exp_name] = {"human": res_h, "qwen": res_q}

    rows_11.append(
        {
            "Model / Ablation": exp_name,
            "Human-Trained Macro-F1": f"{res_h['macro_f1_mean']:.3f} ± {res_h['macro_f1_std']:.3f}",
            "Qwen-Trained Macro-F1": f"{res_q['macro_f1_mean']:.3f} ± {res_q['macro_f1_std']:.3f}",
            "Human-Trained UAR": f"{res_h['uar_mean']:.3f} ± {res_h['uar_std']:.3f}",
            "Qwen-Trained UAR": f"{res_q['uar_mean']:.3f} ± {res_q['uar_std']:.3f}",
            "Human Rare-F1": f"{res_h['rare_f1_mean']:.3f} ± {res_h['rare_f1_std']:.3f}",
            "Qwen Rare-F1": f"{res_q['rare_f1_mean']:.3f} ± {res_q['rare_f1_std']:.3f}",
            "_h_f1": res_h["macro_f1_mean"],
        }
    )

results_11_df = pd.DataFrame(rows_11)
display(results_11_df.drop(columns=["_h_f1"]))
results_11_df.drop(columns=["_h_f1"]).to_csv(ARTIFACT_DIR / "task2_emotion_11class_results.csv", index=False)
"""
        )
    )

    cells.append(
        code(
            """
# 4.3 7-Class Comparison (Qwen 7-class space vs 11-class human space)
le_7 = LabelEncoder().fit(sorted(df["human_label_7"].unique()))
classes_7 = [str(c) for c in le_7.classes_]
y_human_7 = le_7.transform(df["human_label_7"])
llm7_mask = df["llm_label_7"].isin(le_7.classes_).values
y_qwen_7 = np.full(len(df), -1, dtype=int)
y_qwen_7[llm7_mask] = le_7.transform(df.loc[llm7_mask, "llm_label_7"])

rows_7 = []
for exp_name, emb_key, kind, params in [
    ("LogReg (xlmr_mean, balanced)", "xlmr_mean", "logreg", {"class_weight": "balanced"}),
    ("MLP-CE (xlmr_mean) [Baseline]", "xlmr_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP + FocalLoss + BalancedSampler [Ours]", "xlmr_mean", "mlp", {"use_focal": True, "use_sampler": True}),
]:
    fn = run_loeo_logreg if kind == "logreg" else run_loeo_mlp
    res_h7 = summarize_seeds(
        fn,
        X=EMB[emb_key],
        y_train_src=y_human_7,
        y_eval_human=y_human_7,
        episodes=episodes,
        valid_train_mask=human_valid_mask,
        class_names=classes_7,
        **params,
    )
    res_q7 = summarize_seeds(
        fn,
        X=EMB[emb_key],
        y_train_src=y_qwen_7,
        y_eval_human=y_human_7,
        episodes=episodes,
        valid_train_mask=llm7_mask,
        class_names=classes_7,
        **params,
    )
    rows_7.append(
        {
            "Setting (7-Class)": exp_name,
            "Human-Trained Macro-F1": f"{res_h7['macro_f1_mean']:.3f} ± {res_h7['macro_f1_std']:.3f}",
            "Qwen-Trained Macro-F1": f"{res_q7['macro_f1_mean']:.3f} ± {res_q7['macro_f1_std']:.3f}",
            "Human-Trained UAR": f"{res_h7['uar_mean']:.3f} ± {res_h7['uar_std']:.3f}",
            "Qwen-Trained UAR": f"{res_q7['uar_mean']:.3f} ± {res_q7['uar_std']:.3f}",
        }
    )

results_7_df = pd.DataFrame(rows_7)
display(results_7_df)
results_7_df.to_csv(ARTIFACT_DIR / "task2_emotion_7class_results.csv", index=False)

# Best Emotion Model Confusion Matrix & Per-Class F1
best_emo_idx = int(results_11_df["_h_f1"].idxmax())
best_emo_name = results_11_df.loc[best_emo_idx, "Model / Ablation"]
best_emo_preds = saved_runs[best_emo_name]["human"]["ref_preds"]
print(f"Best 11-Class Emotion Model: {best_emo_name}")
print(classification_report(y_human_11, best_emo_preds, target_names=emo_classes, zero_division=0))

cm_best_emo = confusion_matrix(y_human_11, best_emo_preds, labels=list(range(len(emo_classes))))
plt.figure(figsize=(10, 8))
sns.heatmap(cm_best_emo, annot=True, fmt="d", cmap="Oranges", xticklabels=emo_classes, yticklabels=emo_classes)
plt.xlabel("Predicted Emotion")
plt.ylabel("True Human Emotion")
plt.title(f"Best Emotion Model ({best_emo_name}) — LOEO Confusion Matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "task2_best_emotion_cm.png", dpi=200)
plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # Task 3: Genre Classification (Clip & Episode Level)
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 5. Task 3: Genre Classification (Clip Level vs. Episode Level) (12 Marks)

We train clip-level genre classifiers on the 6 normalized multi-episode genres under **4-fold LOEO** across 3 seeds, then aggregate clip predictions to the **episode level** via:
- **Majority vote** over predicted clip genres in the episode.
- **Averaged probabilities** across all clips in the episode (evaluated against the episode's dominant ground-truth genre).
"""
        )
    )

    cells.append(
        code(
            """
le_gen = LabelEncoder().fit(sorted(df["clean_genre"].unique()))
genre_classes = [str(c) for c in le_gen.classes_]
y_genre = le_gen.transform(df["clean_genre"])

# Episode-level ground-truth dominant genre
ep_true_genre = df.groupby("episode")["clean_genre"].agg(lambda s: s.value_counts().index[0])

genre_exps = [
    ("LogReg (xlmr_mean, balanced)", "xlmr_mean", "logreg", {"class_weight": "balanced"}),
    ("MLP-CE (xlmr_mean)", "xlmr_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP-CE (mbert_mean)", "mbert_mean", "mlp", {"use_focal": False, "use_sampler": False}),
    ("MLP + BalancedSampler", "xlmr_mean", "mlp", {"use_focal": False, "use_sampler": True}),
]

genre_rows = []
best_genre_score = -1.0
best_genre_name = None
best_genre_preds = None

for exp_name, emb_key, kind, params in genre_exps:
    fn = run_loeo_logreg if kind == "logreg" else run_loeo_mlp
    clip_f1s, clip_uars, maj_accs, avgp_accs = [], [], [], []
    ref_preds = None
    for idx_s, s in enumerate(SEEDS):
        m, preds, probs = fn(
            X=EMB[emb_key],
            y_train_src=y_genre,
            y_eval_human=y_genre,
            episodes=episodes,
            valid_train_mask=human_valid_mask,
            class_names=genre_classes,
            seed=s,
            **params,
        )
        clip_f1s.append(m["macro_f1"])
        clip_uars.append(m["uar"])

        # Episode-level aggregation
        ep_df = pd.DataFrame({"episode": df["episode"], "pred": preds})
        maj_correct, prob_correct = 0, 0
        for ep_name, grp in ep_df.groupby("episode"):
            true_ep_lbl = ep_true_genre[ep_name]
            maj_pred = le_gen.inverse_transform([grp["pred"].value_counts().index[0]])[0]
            mean_p = probs[grp.index].mean(axis=0)
            avgp_pred = le_gen.inverse_transform([int(mean_p.argmax())])[0]
            maj_correct += int(maj_pred == true_ep_lbl)
            prob_correct += int(avgp_pred == true_ep_lbl)
        maj_accs.append(maj_correct / len(ep_true_genre))
        avgp_accs.append(prob_correct / len(ep_true_genre))
        if idx_s == 0:
            ref_preds = preds

    mean_f1 = float(np.mean(clip_f1s))
    if mean_f1 > best_genre_score:
        best_genre_score = mean_f1
        best_genre_name = exp_name
        best_genre_preds = ref_preds

    genre_rows.append(
        {
            "Model": exp_name,
            "Clip Macro-F1": f"{mean_f1:.3f} ± {np.std(clip_f1s):.3f}",
            "Clip UAR": f"{np.mean(clip_uars):.3f} ± {np.std(clip_uars):.3f}",
            "Episode Acc (Maj Vote)": f"{np.mean(maj_accs):.3f} ± {np.std(maj_accs):.3f}",
            "Episode Acc (Mean Prob)": f"{np.mean(avgp_accs):.3f} ± {np.std(avgp_accs):.3f}",
        }
    )

genre_res_df = pd.DataFrame(genre_rows)
display(genre_res_df)
genre_res_df.to_csv(ARTIFACT_DIR / "task3_genre_results.csv", index=False)

print(f"\\nBest Clip-Level Genre Model: {best_genre_name}")
print(classification_report(y_genre, best_genre_preds, target_names=genre_classes, zero_division=0))

cm_gen = confusion_matrix(y_genre, best_genre_preds, labels=list(range(len(genre_classes))))
plt.figure(figsize=(8, 6))
sns.heatmap(cm_gen, annot=True, fmt="d", cmap="Greens", xticklabels=genre_classes, yticklabels=genre_classes)
plt.xlabel("Predicted Genre")
plt.ylabel("True Genre")
plt.title(f"Best Genre Model ({best_genre_name}) — LOEO Confusion Matrix")
plt.tight_layout()
plt.savefig(FIG_DIR / "task3_best_genre_cm.png", dpi=200)
plt.show()
"""
        )
    )

    # ------------------------------------------------------------------
    # Task 4: Emotion Trends Over Time by Genre
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 6. Task 4: Emotion Trends Over Time by Genre (14 Marks)

- Place each clip in a **5-minute bin** using `start_s` (`bin_min = floor(start_s / 300) * 5`).
- Plot emotion trends (neutral vs. key non-neutral emotions) per normalized genre with **95% bootstrap confidence intervals** across episodes/clips, comparing **Human** vs. **Qwen** labels.
- Build per-genre **emotion-transition matrices** $P(e_{t+1} \\mid e_t)$ within consecutive clips of the same episode.
- Run a **permutation test** (1,000 permutations) to test whether genres differ significantly in their temporal emotion trends.
"""
        )
    )

    cells.append(
        code(
            """
df["bin_min"] = (df["start_s"] // 300).astype(int) * 5
df["is_non_neutral_human"] = (df["human_label"] != "neutral").astype(float)
df["is_non_neutral_qwen"] = np.where(
    df["llm_label_clean"].notna(), (df["llm_label_clean"] != "neutral").astype(float), np.nan
)

# 6.1 Non-neutral Emotion Share Over Time by Genre (Human vs Qwen with 95% CI across episodes)
top_genres = sorted(df["clean_genre"].unique())
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
axes = axes.flatten()

for idx, g_name in enumerate(top_genres):
    ax = axes[idx]
    sub = df[df["clean_genre"] == g_name].copy()
    # Aggregate per episode & 5-min bin first so CIs reflect variation across episodes
    ep_bin_h = sub.groupby(["episode", "bin_min"], as_index=False)["is_non_neutral_human"].mean()
    ep_bin_q = (
        sub.dropna(subset=["is_non_neutral_qwen"])
        .groupby(["episode", "bin_min"], as_index=False)["is_non_neutral_qwen"]
        .mean()
    )
    sns.lineplot(
        data=ep_bin_h,
        x="bin_min",
        y="is_non_neutral_human",
        estimator="mean",
        errorbar=("ci", 95),
        marker="o",
        label="Human",
        ax=ax,
    )
    sns.lineplot(
        data=ep_bin_q,
        x="bin_min",
        y="is_non_neutral_qwen",
        estimator="mean",
        errorbar=("ci", 95),
        marker="s",
        linestyle="--",
        label="Qwen",
        ax=ax,
    )
    ax.set_title(f"{g_name} (n={len(sub)})")
    ax.set_xlabel("Episode Time (5-min bins)")
    ax.set_ylabel("Non-Neutral Share")
    ax.set_ylim(-0.05, 1.05)

plt.suptitle("Non-Neutral Emotion Share Over Podcast Time by Genre (Human vs. Qwen, Episode 95% CI)", fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "task4_emotion_trends_by_genre.png", dpi=200)
plt.show()

# 6.1b Per-Emotion 5-Minute Share Trends per Genre (separately for Human and Qwen labels)
focus_emos = ["neutral", "anger", "sad", "happy", "sarcastic"]

def plot_per_emotion_trends(label_col: str, title_prefix: str, out_file: str):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    for idx, g_name in enumerate(top_genres):
        ax = axes[idx]
        sub = df[df["clean_genre"] == g_name].dropna(subset=[label_col]).copy()
        ep_bins = sorted(sub["bin_min"].unique())
        eps = sorted(sub["episode"].unique())
        rows = []
        for ep in eps:
            for b in ep_bins:
                cell = sub[(sub["episode"] == ep) & (sub["bin_min"] == b)]
                if len(cell) == 0:
                    continue
                for emo in focus_emos:
                    rows.append(
                        {
                            "episode": ep,
                            "bin_min": b,
                            "emotion": emo,
                            "share": float((cell[label_col] == emo).mean()),
                        }
                    )
        trend_df = pd.DataFrame(rows)
        if not trend_df.empty:
            sns.lineplot(
                data=trend_df,
                x="bin_min",
                y="share",
                hue="emotion",
                hue_order=focus_emos,
                estimator="mean",
                errorbar=("ci", 95),
                marker="o",
                ax=ax,
                legend=(idx == 2),
            )
        ax.set_title(f"{g_name} ({title_prefix})")
        ax.set_xlabel("Episode Time (5-min bins)")
        ax.set_ylabel("Emotion Share")
        ax.set_ylim(-0.05, 1.05)
        if idx == 2 and ax.get_legend() is not None:
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.suptitle(f"Per-Emotion 5-Minute Trends Across Genres — {title_prefix} Labels (95% CI)", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIG_DIR / out_file, dpi=200, bbox_inches="tight")
    plt.show()

plot_per_emotion_trends("human_label", "Human", "task4_per_emotion_trends_human.png")
plot_per_emotion_trends("llm_label_clean", "Qwen", "task4_per_emotion_trends_qwen.png")

# 6.2 Emotion-Transition Matrices per Genre (Human & Qwen)
def build_transition_matrix(sub_df: pd.DataFrame, col: str, states: list[str]) -> pd.DataFrame:
    counts = pd.DataFrame(0, index=states, columns=states, dtype=float)
    for _, ep_grp in sub_df.sort_values(["episode", "start_s"]).groupby("episode"):
        seq = ep_grp[col].dropna().apply(lambda x: x if x in states else "other").tolist()
        for a, b in zip(seq[:-1], seq[1:]):
            counts.loc[a, b] += 1
    row_sums = counts.sum(axis=1).replace(0, 1.0)
    return counts.div(row_sums, axis=0)

states = focus_emos + ["other"]
fig_h, axes_h = plt.subplots(2, 3, figsize=(18, 10))
axes_h = axes_h.flatten()
fig_q, axes_q = plt.subplots(2, 3, figsize=(18, 10))
axes_q = axes_q.flatten()

disagree_rows = []
for idx, g_name in enumerate(top_genres):
    sub_g = df[df["clean_genre"] == g_name]
    tm_h = build_transition_matrix(sub_g, "human_label", states)
    tm_q = build_transition_matrix(sub_g, "llm_label_clean", states)
    sns.heatmap(tm_h, annot=True, fmt=".2f", cmap="Purples", vmin=0, vmax=1, ax=axes_h[idx], cbar=(idx == 2))
    axes_h[idx].set_title(f"Human Transitions: {g_name}")
    axes_h[idx].set_xlabel("Next Clip Emotion")
    axes_h[idx].set_ylabel("Current Clip Emotion")

    sns.heatmap(tm_q, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes_q[idx], cbar=(idx == 2))
    axes_q[idx].set_title(f"Qwen Transitions: {g_name}")
    axes_q[idx].set_xlabel("Next Clip Emotion")
    axes_q[idx].set_ylabel("Current Clip Emotion")

    h_share = sub_g["is_non_neutral_human"].mean()
    q_share = sub_g["is_non_neutral_qwen"].dropna().mean()
    tm_l1 = float(np.abs(tm_h.values - tm_q.values).mean())
    disagree_rows.append(
        {
            "Genre": g_name,
            "Clips": len(sub_g),
            "Human Non-Neutral %": round(100 * h_share, 1),
            "Qwen Non-Neutral %": round(100 * q_share, 1),
            "Share Gap (pp)": round(100 * (h_share - q_share), 1),
            "Transition Matrix Mean L1 Diff": round(tm_l1, 3),
        }
    )

fig_h.tight_layout()
fig_h.savefig(FIG_DIR / "task4_transition_matrices_human.png", dpi=200)
fig_q.tight_layout()
fig_q.savefig(FIG_DIR / "task4_transition_matrices_qwen.png", dpi=200)
plt.show()

disagree_df = pd.DataFrame(disagree_rows)
print("Qwen vs. Human Trend & Transition Disagreement by Genre:")
display(disagree_df)
disagree_df.to_csv(ARTIFACT_DIR / "task4_qwen_human_disagreement.csv", index=False)

# 6.3 Pairwise Permutation Tests Across All Genre Pairs (Temporal Trend Slopes)
def fast_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5 or np.unique(x).size < 2:
        return 0.0
    xm = x - x.mean()
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, y - y.mean()) / denom) if denom > 0 else 0.0

from itertools import combinations
rng = np.random.default_rng(42)
perm_rows = []
for g_a, g_b in combinations(top_genres, 2):
    sub_ab = df[df["clean_genre"].isin([g_a, g_b])]
    x_ab = sub_ab["bin_min"].to_numpy(dtype=np.float64)
    y_ab = sub_ab["is_non_neutral_human"].to_numpy(dtype=np.float64)
    mask_a = (sub_ab["clean_genre"] == g_a).to_numpy()
    obs_diff = abs(fast_slope(x_ab[mask_a], y_ab[mask_a]) - fast_slope(x_ab[~mask_a], y_ab[~mask_a]))

    perm_mask = mask_a.copy()
    perm_diffs = np.empty(1000, dtype=np.float64)
    for k in range(1000):
        rng.shuffle(perm_mask)
        perm_diffs[k] = abs(fast_slope(x_ab[perm_mask], y_ab[perm_mask]) - fast_slope(x_ab[~perm_mask], y_ab[~perm_mask]))
    p_val = float(np.mean(perm_diffs >= obs_diff))
    perm_rows.append({"Genre A": g_a, "Genre B": g_b, "Abs Slope Diff": round(obs_diff, 5), "p_value": round(p_val, 4)})

perm_df = pd.DataFrame(perm_rows).sort_values("p_value")
print("Pairwise Genre Temporal Trend Permutation Tests (1,000 permutations):")
display(perm_df)
perm_df.to_csv(ARTIFACT_DIR / "task4_permutation_tests.csv", index=False)
"""
        )
    )

    # ------------------------------------------------------------------
    # Error Analysis & Export Best Model for Streamlit App
    # ------------------------------------------------------------------
    cells.append(
        md(
            """
## 7. Error Analysis (12+ Concrete Examples), Honest Negative Results & Export for Streamlit

- Print **12 concrete misclassified clips** from our best emotion model (with episode, segment, true label, predicted label, Qwen label, and transcript snippet).
- Train the final deployable `ClassifierMLP` on **all 712 clips** using our best configuration (`xlmr_mean` + Focal Loss + Class-Balanced Sampler) and export weights + config to `artifacts/` so the Streamlit app can load them in `< 2 minutes` on free CPU.
"""
        )
    )

    cells.append(
        code(
            """
# 7.1 Concrete Error Analysis (12 Misclassified Examples)
df_err = df.copy()
df_err["pred_emotion"] = le_emo.inverse_transform(best_emo_preds)
mistakes = df_err[df_err["pred_emotion"] != df_err["human_label"]].copy()
print(f"Total LOEO misclassifications by [{best_emo_name}]: {len(mistakes)} / {len(df_err)}")

sample_mistakes = mistakes.groupby("human_label", group_keys=False).head(2).head(12)
if len(sample_mistakes) < 12:
    extra = mistakes.drop(sample_mistakes.index).head(12 - len(sample_mistakes))
    sample_mistakes = pd.concat([sample_mistakes, extra])

error_table = sample_mistakes[
    ["episode_short", "segment_id", "human_label", "pred_emotion", "llm_label_clean", "clean_genre", "text"]
].copy()
error_table["text"] = error_table["text"].str.slice(0, 120) + "..."
display(error_table)
error_table.to_csv(ARTIFACT_DIR / "error_analysis_12_examples.csv", index=False)

# 7.2 Train & Export Best Text-Only Transformer MLP (holding out 1 episode for Task 5 Streamlit test!)
HF_ENCODER_INFO = {
    "xlmr_mean": ("xlm-roberta-base", "mean"),
    "xlmr_cls": ("xlm-roberta-base", "cls"),
    "mbert_mean": ("bert-base-multilingual-cased", "mean"),
}
deploy_candidates = [
    (saved_runs[name]["human"]["macro_f1_mean"], name, emb_key, params)
    for name, emb_key, kind, params in experiments
    if kind == "mlp" and emb_key in HF_ENCODER_INFO
]
_, deploy_name, deploy_emb_key, deploy_params = max(deploy_candidates, key=lambda t: t[0])
encoder_hf_name, encoder_pooling = HF_ENCODER_INFO[deploy_emb_key]
print(f"Selected deployable model: {deploy_name} ({encoder_hf_name}, pooling={encoder_pooling})")

# Hold out episode 0320 (120 clips) so Streamlit testing uses a genuinely unseen episode
heldout_ep = sorted(df["episode"].unique())[2]
train_deploy_mask = (df["episode"] != heldout_ep).values
print(f"Training deployable weights on {train_deploy_mask.sum()} clips; holding out {heldout_ep[:25]} ({(~train_deploy_mask).sum()} clips) for Streamlit test.")

set_seed(42)
X_deploy = EMB[deploy_emb_key][train_deploy_mask]
y_deploy = y_human_11[train_deploy_mask]
feat_mean = X_deploy.mean(axis=0).astype(np.float32)
feat_std = (X_deploy.std(axis=0) + 1e-6).astype(np.float32)
X_deploy_norm = (X_deploy - feat_mean) / feat_std

full_ds = VectorDataset(X_deploy_norm, y_deploy)
if deploy_params.get("use_sampler", False):
    full_sampler = ClassBalancedSampler(y_deploy, beta=0.7, seed=42)
    full_loader = DataLoader(full_ds, batch_size=32, sampler=full_sampler)
else:
    g_full = torch.Generator().manual_seed(42)
    full_loader = DataLoader(full_ds, batch_size=32, shuffle=True, generator=g_full)

if deploy_params.get("use_focal", False):
    counts = np.bincount(y_deploy, minlength=len(emo_classes)).astype(np.float32)
    alpha_vals = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    if alpha_vals.sum() > 0:
        alpha_vals = alpha_vals / alpha_vals.mean()
    crit = FocalLoss(gamma=2.0, alpha=torch.tensor(alpha_vals, dtype=torch.float32))
else:
    crit = nn.CrossEntropyLoss()

deploy_model = ClassifierMLP(X_deploy.shape[1], len(emo_classes)).to(DEVICE)
opt = torch.optim.AdamW(deploy_model.parameters(), lr=1e-3, weight_decay=1e-2)

deploy_model.train()
for _ in range(35):
    for bx, by in full_loader:
        bx, by = bx.to(DEVICE), by.to(DEVICE)
        opt.zero_grad()
        loss = crit(deploy_model(bx), by)
        loss.backward()
        opt.step()

torch.save(
    {
        "state_dict": deploy_model.cpu().state_dict(),
        "input_dim": int(X_deploy.shape[1]),
        "num_classes": len(emo_classes),
        "classes": emo_classes,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "encoder_name": encoder_hf_name,
        "pooling": encoder_pooling,
        "model_label": deploy_name,
        "heldout_episode": heldout_ep,
    },
    ARTIFACT_DIR / "best_emotion_model.pt",
)
print("Exported deployable weights ->", ARTIFACT_DIR / "best_emotion_model.pt")

# Export unlabeled held-out episode CSV locally for testing Streamlit (NEVER push this CSV to GitHub!)
heldout_df = df.loc[~train_deploy_mask, ["segment_id", "speaker", "start_s", "text"]].rename(
    columns={"text": "transcript"}
)
heldout_df.to_csv(ARTIFACT_DIR / "heldout_test_episode_do_not_upload_to_github.csv", index=False)
print("Saved local Streamlit test CSV -> artifacts/heldout_test_episode_do_not_upload_to_github.csv")
"""
        )
    )

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    nb = build_notebook()
    out_path = "phase2_experiments.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully generated {out_path} with {len(nb['cells'])} cells.")
