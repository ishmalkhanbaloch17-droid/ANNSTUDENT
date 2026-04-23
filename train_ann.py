"""
train_ann.py
============
ANN-Based Student Performance Evaluator
Task 1 → Task 8: Load, preprocess, train, evaluate, and save the model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (works without a display)
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

# ──────────────────────────────────────────────────────────────────────────────
# TASK 1 — Understand the Dataset
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 1 — Dataset Overview")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")

print(f"\nShape : {df.shape}  ({df.shape[0]} students, {df.shape[1]} columns)")
print(f"\nColumn names : {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())

print("""
Column descriptions
-------------------
  attendance  : % of classes the student attended         (0–100)
  assignment  : marks scored in assignments                (0–100)
  quiz        : marks scored in quiz tests                 (0–100)
  mid         : marks scored in mid-term exam              (0–100)
  study_hours : average daily self-study hours             (0–24)
  result      : PASS (1) or FAIL (0) — TARGET variable

Problem type → CLASSIFICATION
Reason: The target 'result' has two discrete classes (0 = Fail, 1 = Pass).
We are not predicting a continuous numeric value, so regression is not applicable.
""")

print("Class distribution:")
print(df["result"].value_counts().rename({0: "Fail (0)", 1: "Pass (1)"}))

# ──────────────────────────────────────────────────────────────────────────────
# TASK 3 — Data Preprocessing
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3 — Data Preprocessing")
print("=" * 60)

X = df[["attendance", "assignment", "quiz", "mid", "study_hours"]]
y = df["result"]

print(f"\nInput features (X) shape : {X.shape}")
print(f"Target variable (y) shape: {y.shape}")

# 80 / 20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# StandardScaler — zero mean, unit variance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("""
Why scaling is required in ANN
-------------------------------
ANN weights are updated using gradient descent. If features have very
different ranges (e.g. attendance 0-100 vs study_hours 0-24), the loss
surface becomes elongated and gradients point in inconsistent directions.
StandardScaler centres each feature to mean=0 and std=1, making the loss
surface more spherical → faster, stable convergence and better accuracy.
""")

# ──────────────────────────────────────────────────────────────────────────────
# TASK 4 & 5 — Build & Train ANN
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("TASK 4 & 5 — Build & Train ANN Model")
print("=" * 60)

print("""
ANN Concepts
------------
  Neurons         : Basic computing units. Each neuron receives weighted
                    inputs, sums them, applies an activation function,
                    and passes the result forward.
  Hidden Layers   : Intermediate layers between input and output.
                    They allow the network to learn non-linear patterns.
  Activation Fn   : A non-linear function (e.g. ReLU, Sigmoid) applied
                    to a neuron's output. Without it, stacking layers
                    would be equivalent to a single linear model.

Architecture chosen
-------------------
  Input  layer  : 5 neurons  (one per feature)
  Hidden layer 1: 16 neurons  (ReLU activation)
  Hidden layer 2: 8  neurons  (ReLU activation)
  Output layer  : 1 neuron   (Sigmoid → class probability)
""")

model = MLPClassifier(
    hidden_layer_sizes=(16, 8),   # two hidden layers
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42,
    verbose=False,
    n_iter_no_change=20,
    early_stopping=True,
    validation_fraction=0.1,
)

print("Training ANN …")
model.fit(X_train_scaled, y_train)

print(f"\nTraining complete!")
print(f"  Iterations run      : {model.n_iter_}")
print(f"  Best validation loss: {model.best_validation_score_:.4f}")
print(f"  Converged           : {model.n_iter_ < model.max_iter}")

# ──────────────────────────────────────────────────────────────────────────────
# TASK 6 — Evaluate Model
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 6 — Model Evaluation")
print("=" * 60)

y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)

print(f"\nAccuracy : {acc * 100:.2f}%")
print("""
What accuracy means here
------------------------
Out of every 100 students in the test set, the model correctly
predicted Pass or Fail for ~{acc:.0f} of them.

Limitation: accuracy alone is misleading when classes are imbalanced.
The confusion matrix and classification report give a fuller picture.
""".format(acc=acc * 100))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
print("""
  Rows = Actual class   |  Cols = Predicted class
  [TN  FP]              |  TN = correctly predicted Fail
  [FN  TP]              |  TP = correctly predicted Pass
                        |  FP = predicted Pass but actually Fail
                        |  FN = predicted Fail but actually Pass
""")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# Plot & save confusion matrix
fig, ax = plt.subplots(figsize=(5, 4))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix — ANN Student Evaluator")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Confusion matrix plot saved → confusion_matrix.png")

# ──────────────────────────────────────────────────────────────────────────────
# TASK 7 — Evaluation Function
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 7 — evaluate_student() function (demo)")
print("=" * 60)

def evaluate_student(attendance, assignment, quiz, mid, study_hours,
                     _model=model, _scaler=scaler):
    """
    Predict whether a new student will Pass (1) or Fail (0).

    Parameters
    ----------
    attendance   : int/float  – attendance percentage (0-100)
    assignment   : int/float  – assignment score (0-100)
    quiz         : int/float  – quiz score (0-100)
    mid          : int/float  – mid-term score (0-100)
    study_hours  : int/float  – daily study hours

    Returns
    -------
    dict with keys: 'prediction' (0/1), 'label' (Fail/Pass),
                    'probability_pass' (float 0-1)
    """
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = _scaler.transform(features)
    pred      = _model.predict(features_scaled)[0]
    prob_pass = _model.predict_proba(features_scaled)[0][1]
    label = "Pass ✅" if pred == 1 else "Fail ❌"
    return {
        "prediction"      : int(pred),
        "label"           : label,
        "probability_pass": round(float(prob_pass), 4),
    }

# Demo calls
examples = [
    (90, 95, 88, 80, 10, "High achiever"),
    (40, 30, 25, 20,  1, "Struggling student"),
    (75, 70, 65, 60,  6, "Average student"),
]
for att, asgn, quiz, mid, sh, desc in examples:
    result = evaluate_student(att, asgn, quiz, mid, sh)
    print(f"  [{desc}]  → {result['label']}  "
          f"(Pass probability: {result['probability_pass']:.1%})")

# ──────────────────────────────────────────────────────────────────────────────
# TASK 8 — Save Model & Scaler
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 8 — Saving Model & Scaler")
print("=" * 60)

joblib.dump(model,  "model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Saved → model.joblib")
print("Saved → scaler.joblib")
print("""
Why BOTH must be saved
----------------------
The model learned on SCALED data. If you feed raw (unscaled) values at
prediction time, the numbers are in a completely different range and the
model will output garbage predictions. The scaler must be loaded and applied
BEFORE every prediction — that's why both files travel together.
""")

print("=" * 60)
print("Training pipeline complete! ✅")
print("=" * 60)
