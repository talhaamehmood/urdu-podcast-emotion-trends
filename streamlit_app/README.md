# Urdu Podcast Emotion Analyzer (Task 5)

Deployable Streamlit application for clip-level emotion prediction and 5-minute temporal trend analysis.

## Repository Contents (No Data Rule)
Only code and trained model weights are stored here:
- `app.py`
- `requirements.txt`
- `artifacts/best_emotion_model.pt` (exported by `phase2_experiments.ipynb`)

**Do NOT commit any project CSVs, audio files, or human/LLM labels to this repository.**

## Local Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repository containing **only** the contents of `streamlit_app/` (including `artifacts/best_emotion_model.pt`).
2. Go to https://share.streamlit.io, connect your GitHub repository, set Main file path to `app.py`, and click **Deploy**.
3. Upload a held-out podcast CSV with `start_s` and `transcript` columns to test and capture your report screenshot.
