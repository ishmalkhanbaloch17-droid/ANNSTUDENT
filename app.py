"""
app.py
======
Streamlit web UI for the ANN Student Performance Evaluator.

Run with:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Load model & scaler (cached so they're loaded only once) ──────────────────
@st.cache_resource
def load_model():
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler


try:
    model, scaler = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Helper: evaluate student ──────────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)
    pred            = model.predict(features_scaled)[0]
    proba           = model.predict_proba(features_scaled)[0]
    return int(pred), float(proba[0]), float(proba[1])


def get_performance_tier(prob_pass):
    if prob_pass >= 0.80:
        return "High", "🟢"
    elif prob_pass >= 0.55:
        return "Medium", "🟡"
    else:
        return "Low", "🔴"


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎓 ANN Student Performance Evaluator")
st.markdown(
    "This tool uses a trained **Artificial Neural Network** to predict "
    "whether a student will **Pass** or **Fail** based on their academic profile."
)
st.markdown("---")

if not model_loaded:
    st.error(
        "⚠️  Model files not found (`model.joblib` / `scaler.joblib`).  \n"
        "Please run `python train_ann.py` first to train and save the model."
    )
    st.stop()

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("Attendance (%)",   min_value=0,  max_value=100, value=75, step=1)
    assignment  = st.slider("Assignment Score",  min_value=0,  max_value=100, value=70, step=1)
    study_hours = st.slider("Daily Study Hours", min_value=0,  max_value=24,  value=5,  step=1)

with col2:
    quiz = st.slider("Quiz Score",    min_value=0, max_value=100, value=65, step=1)
    mid  = st.slider("Mid-Term Score", min_value=0, max_value=100, value=60, step=1)

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔍 Evaluate Student", use_container_width=True):
    pred, prob_fail, prob_pass = evaluate_student(
        attendance, assignment, quiz, mid, study_hours
    )
    tier, tier_icon = get_performance_tier(prob_pass)

    st.markdown("### 📊 Prediction Result")

    if pred == 1:
        st.success(f"## ✅  PASS   (Confidence: {prob_pass:.1%})")
    else:
        st.error(f"## ❌  FAIL   (Confidence: {prob_fail:.1%})")

    # Performance tier (bonus)
    st.info(f"**Performance Tier:** {tier_icon} {tier}")

    # Probability bar chart
    fig, ax = plt.subplots(figsize=(5, 2.5))
    bars = ax.barh(["Fail", "Pass"], [prob_fail, prob_pass],
                   color=["#e74c3c", "#2ecc71"], edgecolor="white")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    ax.set_title("Model Confidence")
    for bar, val in zip(bars, [prob_fail, prob_pass]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Interpretation
    st.markdown("#### 💡 Interpretation")
    if prob_pass >= 0.80:
        st.write("The student shows **strong performance** across all indicators. Very likely to pass.")
    elif prob_pass >= 0.60:
        st.write("The student has a **moderate chance** of passing. Focus on weaker areas to improve.")
    elif prob_pass >= 0.40:
        st.write("The student is **borderline**. Significant effort is needed to secure a pass.")
    else:
        st.write("The student is at **high risk of failing**. Immediate academic support is recommended.")

    # Feature summary
    st.markdown("#### 📌 Input Summary")
    st.table({
        "Feature"     : ["Attendance", "Assignment", "Quiz", "Mid-Term", "Study Hours"],
        "Value"       : [attendance, assignment, quiz, mid, study_hours],
    })

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with scikit-learn MLPClassifier · Deep Learning Assignment")
