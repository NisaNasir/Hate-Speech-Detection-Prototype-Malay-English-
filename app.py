import json
import os
import sys
import time

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)   # lets joblib import preprocessing.py, wherever the app is launched from

st.set_page_config(page_title="Real-Time Manglish Content Moderation", page_icon="🛡️", layout="wide")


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

st.title("🛡️ Toxic Language Moderation Engine (Malay–English)")
st.caption(f"CPU prototype for bilingual Malay–English social media text | model: {meta['model']} | "
           f"tuned θ* = {meta['theta']:.2f}")

st.sidebar.header("Moderation Settings")
default_theta = float(min(max(meta["theta"], 0.05), 0.95))
decision_threshold = st.sidebar.slider(
    "Decision Threshold (θ)", min_value=0.05, max_value=0.95, value=default_theta, step=0.01,
    help="Lower θ catches more toxic posts (fewer false negatives) but flags more safe posts (more false positives).")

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
                st.error("### Classification: TOXIC 🚫")
            else:
                st.success("### Classification: SAFE ✅")
        with c2:
            st.metric("Toxicity probability", f"{prob * 100:.2f}%")
        with c3:
            st.metric("End-to-end CPU latency", f"{latency:.2f} ms")

        st.subheader("🔍 Preprocessing Pipeline Inspection")
        clean = pipe.named_steps["prep"].transform([user_input])[0]
        st.table(pd.DataFrame({"Pipeline Stage": ["1. Raw input", "2. Normalised text (what the model sees)"],
                               "Text": [user_input, clean]}))
        st.caption("Research prototype: scores reflect the training data's labels and limitations, "
                   "so treat results as decision support, not a final moderation decision.")
    else:
        st.warning("Please enter text to evaluate.")
