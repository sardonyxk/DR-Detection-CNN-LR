"""Logistic Regression classifier for Diabetic Retinopathy severity grading."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


def train_lr(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    """Train multinomial Logistic Regression on CNN feature vectors."""
    if X_train.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {X_train.shape}.")
        
    if len(X_train) != len(y_train):
        raise ValueError("Number of feature vectors and labels must match.")

    classifier = LogisticRegression(
        solver="saga",
        max_iter=500,
        C=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    
    classifier.fit(X_train, y_train)
    return classifier


def predict_lr(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def save_lr(model: LogisticRegression, filepath: str) -> None:
    joblib.dump(model, filepath)


def load_lr(filepath: str) -> LogisticRegression:
    return joblib.load(filepath)