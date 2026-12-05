# Urdu Podcast Emotion, Genre & Temporal Trend Analysis (Deep Learning Project — Phase 2)

**Authors:** Talha Mehmood (`23F-0504`) & Abrar Fazal (`23F-0619`)  
**Live Streamlit App:** https://urdu-podcast-emotion-trends-4fujryimx4m6lpgixkjiqd.streamlit.app/

An end-to-end NLP & Deep Learning pipeline analyzing **emotion classification**, **genre classification**, and **temporal emotion dynamics** across Urdu podcast episodes, comparing weak LLM annotations (`Qwen`) against human gold-standard labels (`human_label`) and deploying the best emotion classifier as a CPU-ready Streamlit web application.

> **Data Privacy Notice:** In compliance with the course data-use policy, **no raw podcast audio, episode CSVs, or ground-truth labels are included in this repository**. Only source code, reproducible experiment scripts, trained model weights (`best_emotion_model.pt`), and documentation are hosted here.

---

## Key Highlights & Findings

- **Multilingual Encoders & Pooling (Task 1):** Extracted and cached `fp16` representations from `xlm-roberta-base` (mean vs. `[CLS]` pooling), `bert-base-multilingual-cased`, and a 100-dim `Word2Vec` skip-gram model, plus `xlm-roberta-base` fused with `audio_features` summaries. Visualized 2D manifolds using symmetric PyTorch **Autoencoders**.
- **Qwen vs. Human Label Agreement (Task 2):** Qwen (`llm_label`) achieves only fair agreement with human annotations ($\kappa = 0.3079$ exact; $\kappa = 0.3196$ 7-class) and scores **0.0% recall** on 7 nuanced human emotions (`sarcastic`, `sympathetic`, `contempt`, `hopeful`, `excited`, `surprise`, `fear`).
- **From-Scratch Imbalance-Robust Training (Advanced Component):** Implemented `FocalLoss` ($\gamma=2.0$) and `ClassBalancedSampler` ($w_i \propto n_{y_i}^{-0.7}$) from scratch in PyTorch. Under strict **4-fold Leave-One-Episode-Out (LOEO)** cross-validation across 3 random seeds (`42, 123, 777`), our model improves 11-class Human Macro-F1 (`0.103 ± 0.002` $\to$ `0.111 ± 0.002`) and boosts rare-emotion F1 by **+39% relative** (`0.023` $\to$ `0.032`).
- **Clip- vs. Episode-Level Genre Classification (Task 3):** Mapped 38 noisy clip-level genre tags into 6 canonical multi-episode genres and compared Logistic Regression and PyTorch MLPs across clip and episode aggregation (majority vote & mean probability).
- **Temporal Emotion Trends & Permutation Tests (Task 4):** Binned episodes into 5-minute intervals, built per-genre emotion transition matrices, quantified Qwen vs. Human non-neutral share gaps (7.2–25.0 pp), and ran 1,000-iteration pairwise permutation tests (8/15 genre pairs statistically significant at $p < 0.05$, e.g. `Lifestyle & Personal` vs. `Politics & Law`, $p = 0.002$).
- **Deployed Streamlit App (Task 5):** CPU-ready web app ([`streamlit_app/app.py`](streamlit_app/app.py)) using `@st.cache_resource` to classify ~120–150 podcast clips in under 2 minutes, export predictions CSV, and plot 5-minute emotion trends + clip timelines.

---

## Repository Structure

```text
.
├── build_notebook.py                 # Reproducible generator for the Colab/Kaggle notebook
├── phase2_experiments.ipynb          # Complete Tasks 1–4 + Advanced Component + Export notebook
├── report_ieee.tex                   # 4-page IEEE two-column LaTeX report
├── report_ieee.docx                  # 4-page IEEE two-column Word report with figures & tables
├── requirements.txt                  # Python dependencies (also used by Streamlit Cloud)
└── streamlit_app/
    ├── app.py                        # Task 5 Streamlit web application
    ├── requirements.txt              # Streamlit app dependencies
    ├── README.md                     # App-specific deployment notes
    └── artifacts/
        └── best_emotion_model.pt     # Exported XLM-R + ClassifierMLP weights (trained on 3 episodes)
```

---

## Results Summary (4-Fold LOEO, 3 Seeds)

| Model / Ablation | Human Macro-F1 | Qwen Macro-F1 | Human UAR | Human Rare-F1 |
|---|---:|---:|---:|---:|
| LogReg (`xlmr_mean`, balanced) | `0.095 ± 0.000` | **`0.118 ± 0.000`** | `0.089 ± 0.000` | `0.017 ± 0.000` |
| MLP-CE (`xlmr_mean`) [Baseline] | `0.103 ± 0.002` | `0.099 ± 0.003` | `0.101 ± 0.002` | `0.023 ± 0.003` |
| MLP-CE (`xlmr_cls`) | `0.095 ± 0.004` | `0.097 ± 0.002` | `0.095 ± 0.005` | `0.024 ± 0.004` |
| MLP-CE (`mbert_mean`) | `0.079 ± 0.003` | `0.087 ± 0.005` | `0.080 ± 0.004` | `0.008 ± 0.003` |
| MLP-CE (`w2v_mean`) | `0.077 ± 0.005` | `0.093 ± 0.002` | `0.074 ± 0.004` | `0.015 ± 0.005` |
| MLP-CE (`xlmr+audio`) | **`0.111 ± 0.005`** | `0.097 ± 0.001` | **`0.109 ± 0.005`** | **`0.032 ± 0.007`** |
| MLP + FocalLoss + BalancedSampler (Ours) | **`0.111 ± 0.002`** | `0.108 ± 0.006` | **`0.109 ± 0.002`** | **`0.032 ± 0.002`** |

---

## How to Run

### 1. Experiments Notebook (Google Colab / Kaggle)
1. Upload `phase2_experiments.ipynb` and your episode CSV files to `/content/` (Colab) or `/kaggle/input/`.
2. Select a free **T4 GPU** runtime and run all cells top-to-bottom.
3. Outputs (`artifacts/` and `figures/`) and deployable weights (`artifacts/best_emotion_model.pt`) are generated automatically.

### 2. Streamlit Web App (Local or Streamlit Community Cloud)
```bash
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```
To deploy on [Streamlit Community Cloud](https://share.streamlit.io), point **Main file path** to `streamlit_app/app.py`. Upload any podcast episode CSV with `start_s` and `transcript` columns to generate predictions and temporal trend plots.
