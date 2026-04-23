"""
predict.py
==========
Reusable evaluation module.
Loads the saved model + scaler and exposes evaluate_student().
Can also be run directly from the command line (Task 9 Option A).
"""

import numpy as np
import joblib
import sys
import os


def load_artifacts(model_path="model.joblib", scaler_path="scaler.joblib"):
    """Load trained ANN and scaler from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. "
            "Please run train_ann.py first."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler file '{scaler_path}' not found. "
            "Please run train_ann.py first."
        )
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def evaluate_student(attendance, assignment, quiz, mid, study_hours,
                     model=None, scaler=None):
    """
    Predict whether a student will Pass or Fail.

    Parameters
    ----------
    attendance   : float  – attendance %      (0–100)
    assignment   : float  – assignment score  (0–100)
    quiz         : float  – quiz score        (0–100)
    mid          : float  – mid-term score    (0–100)
    study_hours  : float  – daily study hours (0–24)
    model, scaler: (optional) pre-loaded objects; loaded from disk if None.

    Returns
    -------
    dict:
        prediction       : int   – 0 (Fail) or 1 (Pass)
        label            : str   – "Fail ❌" or "Pass ✅"
        probability_pass : float – model confidence for Pass (0–1)
        probability_fail : float – model confidence for Fail (0–1)
        interpretation   : str   – plain-language explanation
    """
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    features        = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)

    pred       = model.predict(features_scaled)[0]
    proba      = model.predict_proba(features_scaled)[0]
    prob_fail  = round(float(proba[0]), 4)
    prob_pass  = round(float(proba[1]), 4)

    label = "Pass ✅" if pred == 1 else "Fail ❌"

    # Build interpretation
    if prob_pass >= 0.80:
        interpretation = "The student shows strong performance indicators and is very likely to pass."
    elif prob_pass >= 0.60:
        interpretation = "The student has a moderate chance of passing. Improvement in weaker areas is recommended."
    elif prob_pass >= 0.40:
        interpretation = "The student is borderline. Significant effort is needed to secure a pass."
    else:
        interpretation = "The student is at high risk of failing. Immediate intervention is recommended."

    return {
        "prediction"       : int(pred),
        "label"            : label,
        "probability_pass" : prob_pass,
        "probability_fail" : prob_fail,
        "interpretation"   : interpretation,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Command-Line Interface (Task 9 Option A)
# ──────────────────────────────────────────────────────────────────────────────
def _get_float(prompt, lo=0, hi=100):
    """Prompt user for a numeric value and validate range."""
    while True:
        try:
            val = float(input(prompt))
            if lo <= val <= hi:
                return val
            print(f"  ⚠  Please enter a value between {lo} and {hi}.")
        except ValueError:
            print("  ⚠  Invalid input. Please enter a number.")


def run_cli():
    print("\n" + "=" * 55)
    print("  🎓  ANN Student Performance Evaluator  (CLI)")
    print("=" * 55)
    print("Enter the student's details below.\n")

    attendance  = _get_float("  Attendance   (0–100)  : ", 0, 100)
    assignment  = _get_float("  Assignment   (0–100)  : ", 0, 100)
    quiz        = _get_float("  Quiz         (0–100)  : ", 0, 100)
    mid         = _get_float("  Mid-term     (0–100)  : ", 0, 100)
    study_hours = _get_float("  Study hours  (0–24 )  : ", 0, 24)

    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    print("\n" + "-" * 55)
    print(f"  Prediction        : {result['label']}")
    print(f"  Pass probability  : {result['probability_pass']:.1%}")
    print(f"  Fail probability  : {result['probability_fail']:.1%}")
    print(f"  Interpretation    : {result['interpretation']}")
    print("-" * 55 + "\n")

    again = input("Evaluate another student? (y/n): ").strip().lower()
    if again == "y":
        run_cli()


if __name__ == "__main__":
    run_cli()
