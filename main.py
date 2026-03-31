"""
main.py
-------
End-to-end cyberbullying detection pipeline.

    python main.py

Steps executed:
    1. Generate synthetic dataset (12,000 posts, 5 categories)
    2. Load & preprocess the text data
    3. Train/test split (80/20 stratified)
    4. Train Logistic Regression with GridSearchCV
    5. Train Linear SVM with GridSearchCV
    6. Evaluate both models & produce visualisations
    7. Save best models to disk
    8. Interactive demo: classify user input
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.evaluate import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_model_comparison,
    print_report,
)
from src.generate_dataset import LABEL_MAP, generate, save_csv
from src.preprocessing import clean_series, clean_text
from src.train import save_model, train_logistic_regression, train_svm

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
#  Configuration
# ═══════════════════════════════════════════════════════════════════════════════
DATASET_SIZE = 12_000
TEST_SIZE = 0.20
RANDOM_STATE = 42
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "cyberbullying_data.csv")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "cyberbullying_cleaned.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")


def banner(text: str) -> None:
    width = max(len(text) + 6, 60)
    print(f"\n{'═' * width}")
    print(f"  {text}")
    print(f"{'═' * width}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 1 — Dataset generation
# ═══════════════════════════════════════════════════════════════════════════════
def step_generate_data():
    banner("STEP 1 · Generating Synthetic Dataset")
    if os.path.exists(RAW_DATA_PATH):
        print(f"  Dataset already exists at {RAW_DATA_PATH}, skipping generation.")
        return
    records = generate(DATASET_SIZE)
    save_csv(records, RAW_DATA_PATH)


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 2 — Load & preprocess
# ═══════════════════════════════════════════════════════════════════════════════
def step_preprocess():
    banner("STEP 2 · Text Preprocessing")
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"  Loaded {len(df)} records from {RAW_DATA_PATH}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Label distribution:\n{df['label_name'].value_counts().to_string()}\n")

    print("  Cleaning text (lowering, removing URLs/mentions/emoji, lemmatising)…")
    df["clean_text"] = clean_series(df["text"])

    # Show a few examples
    print("\n  ── Sample cleaned texts ──")
    for i in range(min(5, len(df))):
        print(f"  [{df.iloc[i]['label_name']:>20}]  {df.iloc[i]['clean_text'][:80]}")

    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\n  [✓] Cleaned dataset saved → {PROCESSED_DATA_PATH}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 3 — Train / test split
# ═══════════════════════════════════════════════════════════════════════════════
def step_split(df):
    banner("STEP 3 · Train / Test Split")
    X = df["clean_text"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"  Training set:  {len(X_train)} samples")
    print(f"  Test set:      {len(X_test)} samples")
    return X_train, X_test, y_train, y_test


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 4 & 5 — Train models
# ═══════════════════════════════════════════════════════════════════════════════
def step_train(X_train, y_train):
    banner("STEP 4 & 5 · Model Training with Hyperparameter Tuning")

    lr_pipeline, lr_cv = train_logistic_regression(X_train, y_train)
    svm_pipeline, svm_cv = train_svm(X_train, y_train)

    save_model(lr_pipeline, "logistic_regression", MODELS_DIR)
    save_model(svm_pipeline, "linear_svm", MODELS_DIR)

    return lr_pipeline, svm_pipeline


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 6 — Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def step_evaluate(lr_pipeline, svm_pipeline, X_test, y_test, y_all):
    banner("STEP 6 · Model Evaluation")

    # Class distribution plot
    plot_class_distribution(y_all, save_dir=OUTPUTS_DIR)

    # Logistic Regression
    lr_pred = lr_pipeline.predict(X_test)
    lr_metrics = print_report(y_test, lr_pred, "Logistic Regression")
    plot_confusion_matrix(y_test, lr_pred, "Logistic Regression", OUTPUTS_DIR)

    # Linear SVM
    svm_pred = svm_pipeline.predict(X_test)
    svm_metrics = print_report(y_test, svm_pred, "Linear SVM")
    plot_confusion_matrix(y_test, svm_pred, "Linear SVM", OUTPUTS_DIR)

    # Comparison
    all_metrics = {"Logistic Regression": lr_metrics, "Linear SVM": svm_metrics}
    plot_model_comparison(all_metrics, OUTPUTS_DIR)

    return all_metrics


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 7 — Interactive demo
# ═══════════════════════════════════════════════════════════════════════════════
def step_demo(pipeline):
    banner("STEP 7 · Interactive Demo")
    print("  Type a social media post and press Enter to classify it.")
    print("  Type 'quit' to exit.\n")

    while True:
        try:
            text = input("  📝 Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit", "q"):
            break
        cleaned = clean_text(text)
        pred = pipeline.predict([cleaned])[0]
        label = LABEL_MAP.get(pred, "unknown")
        print(f"  🏷️  Prediction: {label}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "█" * 60)
    print("  CYBERBULLYING DETECTION ON SOCIAL MEDIA")
    print("  Machine Learning Pipeline")
    print("█" * 60)

    step_generate_data()
    df = step_preprocess()
    X_train, X_test, y_train, y_test = step_split(df)
    lr_pipeline, svm_pipeline = step_train(X_train, y_train)
    metrics = step_evaluate(lr_pipeline, svm_pipeline, X_test, y_test, df["label"].values)

    # Print final summary
    banner("PIPELINE COMPLETE ✅")
    for model, m in metrics.items():
        print(f"  {model:25s}  Accuracy={m['accuracy']:.4f}  F1={m['f1']:.4f}")
    print(f"\n  Models saved in:   {MODELS_DIR}/")
    print(f"  Outputs saved in:  {OUTPUTS_DIR}/")

    # Interactive demo with the best model (pick by F1)
    best_name = max(metrics, key=lambda k: metrics[k]["f1"])
    best_pipeline = lr_pipeline if "Logistic" in best_name else svm_pipeline
    print(f"\n  Best model: {best_name}\n")

    step_demo(best_pipeline)


if __name__ == "__main__":
    main()
