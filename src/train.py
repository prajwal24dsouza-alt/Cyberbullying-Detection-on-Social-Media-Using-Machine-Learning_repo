"""
train.py
--------
Model training module for cyberbullying detection.

Trains Logistic Regression and SVM classifiers with hyperparameter tuning
via GridSearchCV.  Saves the best pipeline (vectorizer + model) to disk.
"""

import os
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_engineering import build_tfidf_vectorizer

# ──────────────────────────────────────────────────────────────────────────────
# Hyperparameter grids
# ──────────────────────────────────────────────────────────────────────────────

LR_PARAM_GRID = {
    "tfidf__max_features": [8_000, 10_000],
    "clf__C": [0.1, 1, 10],
    "clf__penalty": ["l2"],
    "clf__max_iter": [1000],
}

SVM_PARAM_GRID = {
    "tfidf__max_features": [8_000, 10_000],
    "clf__C": [0.1, 1, 10],
    "clf__max_iter": [2000],
}


def _build_pipeline(clf) -> Pipeline:
    """Build a sklearn Pipeline with TF-IDF + classifier."""
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("clf", clf),
    ])


def train_logistic_regression(
    X_train,
    y_train,
    cv: int = 5,
    n_jobs: int = -1,
    verbose: int = 1,
):
    """Train Logistic Regression with grid search.

    Returns
    -------
    best_pipeline : Pipeline
        The best estimator found by GridSearchCV.
    cv_results : dict
        Full cross-validation results.
    """
    pipe = _build_pipeline(LogisticRegression(solver="lbfgs", random_state=42))
    cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    print("\n╔══════════════════════════════════════════════════╗")
    print("║   Training Logistic Regression (GridSearchCV)   ║")
    print("╚══════════════════════════════════════════════════╝\n")

    t0 = time.time()
    gs = GridSearchCV(
        pipe, LR_PARAM_GRID, cv=cv_strat, scoring="f1_weighted",
        n_jobs=n_jobs, verbose=verbose, refit=True,
    )
    gs.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\n  Best F1 (weighted): {gs.best_score_:.4f}")
    print(f"  Best params:       {gs.best_params_}")
    print(f"  Training time:     {elapsed:.1f}s\n")

    return gs.best_estimator_, gs.cv_results_


def train_svm(
    X_train,
    y_train,
    cv: int = 5,
    n_jobs: int = -1,
    verbose: int = 1,
):
    """Train Linear SVM with grid search.

    Returns
    -------
    best_pipeline : Pipeline
        The best estimator found by GridSearchCV.
    cv_results : dict
        Full cross-validation results.
    """
    pipe = _build_pipeline(LinearSVC(dual="auto", random_state=42))
    cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    print("\n╔══════════════════════════════════════════════════╗")
    print("║     Training Linear SVM (GridSearchCV)          ║")
    print("╚══════════════════════════════════════════════════╝\n")

    t0 = time.time()
    gs = GridSearchCV(
        pipe, SVM_PARAM_GRID, cv=cv_strat, scoring="f1_weighted",
        n_jobs=n_jobs, verbose=verbose, refit=True,
    )
    gs.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\n  Best F1 (weighted): {gs.best_score_:.4f}")
    print(f"  Best params:       {gs.best_params_}")
    print(f"  Training time:     {elapsed:.1f}s\n")

    return gs.best_estimator_, gs.cv_results_


def save_model(pipeline, name: str, output_dir: str = "models") -> str:
    """Persist a trained pipeline to disk."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.joblib")
    joblib.dump(pipeline, path)
    print(f"[✓] Model saved → {path}")
    return path
