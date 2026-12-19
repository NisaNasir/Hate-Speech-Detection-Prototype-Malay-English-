import json
import os
import sys
import time

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)   # lets joblib import preprocessing.py, wherever the app is launched from

st.set_page_config(page_title="Hate Speech Detection Prototype", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_artifacts():
    pipe = joblib.load(os.path.join(BASE_DIR, "toxicity_pipeline.pkl"))
    with open(os.path.join(BASE_DIR, "threshold.json")) as f:
        meta = json.load(f)
    return pipe, meta


try:
    pipe, meta = load_artifacts()
except Exception as e:
    st.error(f"Could not load model artifacts: {e}. Keep `toxicity_pipeline.pkl`, `threshold.json` and "
             f"`preprocessing.py` in the same folder as app.py (run the export cell in the notebook first).")
    st.stop()

st.title("🛡️ Hate Speech Detection Prototype (Malay–English)")
st.caption(f"Preliminary screening aid for human moderators | bilingual Malay–English social media text | model: {meta['model']} | "
           f"tuned θ* = {meta['theta']:.2f}")

st.sidebar.header("Moderation Settings")
default_theta = float(min(max(meta["theta"], 0.05), 0.95))
decision_threshold = st.sidebar.slider(
    "Decision Threshold (θ)", min_value=0.05, max_value=0.95, value=default_theta, step=0.01,
    help="Lower θ flags more posts (fewer missed hate-speech posts) but also flags more non-hate posts (more false positives that need human review).")

user_input = st.text_area("Input Comment / Social Media Post:",
                          value="memang toxic gila, dkt b0d0h takleh bawa bincang", height=100)

if st.button("Run Real-Time Moderation"):
    if user_input.strip():
        start = time.perf_counter()
        prob = float(pipe.predict_proba([user_input])[0, 1])          # preprocessing runs inside the pipeline
        latency = (time.perf_counter() - start) * 1000
        is_toxic = prob >= decision_threshold

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            if is_toxic:
                st.error("### Classification: HATE SPEECH 🚫 (flag for human review)")
            else:
                st.success("### Classification: NON-HATE ✅ (not flagged)")
        with c2:
            st.metric("Model score (0 to 1)", f"{prob:.2f}", help="Not a calibrated probability: see the warning below.")
        with c3:
            st.metric("End-to-end CPU latency", f"{latency:.2f} ms")

        st.warning("The score comes from a model trained on one benchmark. Because of source bias and limited generalisability, a high score is not a reliable probability that a post is hate speech. Use it only to rank posts for human review.")

        st.subheader("🔍 Preprocessing Pipeline Inspection")
        clean = pipe.named_steps["prep"].transform([user_input])[0]
        st.table(pd.DataFrame({"Pipeline Stage": ["1. Raw input", "2. Normalised text (what the model sees)"],
                               "Text": [user_input, clean]}))
        st.caption("Research prototype trained on hate vs non-hate annotations. A non-hate result does not mean a post is safe or acceptable, "
                   "and a flag is not a verdict: use this only to prioritise posts for human review, not for automated removal.")
    else:
        st.warning("Please enter text to evaluate.")
