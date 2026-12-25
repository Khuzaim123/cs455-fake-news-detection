"""
Streamlit web app for the CS455 Fake News Detection project.

Needs the files the notebook saves in ./artifacts:
    vocab.json, config.json, cnn.pt, lstm.pt, bilstm.pt

Run:  streamlit run app.py
(Runs on CPU; prediction is cheap, so a modest laptop is fine.)
"""
import os

import streamlit as st

from fakenews_core import load_artifacts, predict_proba_fake

ART_DIR = os.environ.get("FAKENEWS_ARTIFACTS", "artifacts")
MODEL_NAMES = {"cnn": "CNN", "lstm": "LSTM", "bilstm": "BiLSTM"}

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


@st.cache_resource
def load_everything():
    return load_artifacts(ART_DIR)


st.title("📰 Fake News Detector")
st.caption("CS455 Deep Learning Project: CNN vs LSTM vs BiLSTM, trained on the ISOT Fake News Dataset")

try:
    cfg, vocab, models = load_everything()
except FileNotFoundError:
    st.error(f"Model files not found in '{ART_DIR}/'. Run the Colab notebook first; "
             "it saves vocab.json, config.json and the .pt model files there.")
    st.stop()

if not models:
    st.error("No trained model (.pt) files were found.")
    st.stop()

best = cfg.get("best_model", next(iter(models)))
options = list(models)
choice = st.selectbox(
    "Model", options, index=options.index(best) if best in options else 0,
    format_func=lambda k: MODEL_NAMES[k] + ("  (best on test set)" if k == best else ""))
compare = st.checkbox("Show the prediction of all three models", value=True)

text = st.text_area("Paste a news headline or article:", height=220,
                    placeholder="e.g. The president said on Tuesday that the government will ...")

if st.button("Analyse", type="primary"):
    if len(text.split()) < 5:
        st.warning("Please enter at least a sentence or two; very short texts are unreliable.")
    else:
        prep = cfg["preprocessing"]
        keys = options if compare else [choice]
        results = {}
        for k in keys:
            results[k] = predict_proba_fake(
                models[k], vocab, text, cfg["max_len"],
                prep["remove_stopwords"], prep["lemmatize"])

        p = results[choice]
        label = "FAKE" if p >= 0.5 else "REAL"
        conf = p if p >= 0.5 else 1 - p
        if label == "FAKE":
            st.error(f"### {MODEL_NAMES[choice]} prediction: FAKE  ({conf:.1%} confidence)")
        else:
            st.success(f"### {MODEL_NAMES[choice]} prediction: REAL  ({conf:.1%} confidence)")
        st.progress(p, text=f"Probability fake: {p:.1%}")

        if compare and len(results) > 1:
            st.subheader("All models")
            st.table({
                "Model": [MODEL_NAMES[k] for k in results],
                "P(fake)": [f"{v:.1%}" for v in results.values()],
                "Prediction": ["FAKE" if v >= 0.5 else "REAL" for v in results.values()],
                "Test F1": [f"{cfg['models'][k]['test_metrics']['f1']:.4f}" for k in results],
            })

st.divider()
st.caption("⚠️ This tool shows what the models learned from the ISOT dataset (2016–2017 US/world "
           "politics news). It is **not** an independent source of truth about whether a news "
           "item is accurate. Always check trusted sources.")
