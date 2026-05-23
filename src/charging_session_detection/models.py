from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _sample_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_negative_ratio: int,
) -> tuple[pd.DataFrame, pd.Series]:
    positive_index = y_train[y_train == 1].index
    negative_index = y_train[y_train == 0].index
    max_negatives = len(positive_index) * max_negative_ratio

    if len(positive_index) > 0 and len(negative_index) > max_negatives:
        sampled_negative_index = (
            y_train.loc[negative_index]
            .sample(n=max_negatives, random_state=42)
            .index
        )
        train_index = positive_index.union(sampled_negative_index)
        return X_train.loc[train_index], y_train.loc[train_index]

    return X_train, y_train


def chronological_train_test_split(
    measurements: pd.DataFrame,
    test_fraction: float = 0.25,
) -> tuple[pd.Series, pd.Series, pd.Timestamp]:
    """Create a chronological split and remove sessions crossing the cutoff."""
    timestamps = pd.Series(measurements["timestamp"].sort_values().unique())
    cutoff_position = int(len(timestamps) * (1.0 - test_fraction))
    cutoff_position = min(max(cutoff_position, 1), len(timestamps) - 1)
    cutoff = pd.Timestamp(timestamps.iloc[cutoff_position])

    train_mask = measurements["timestamp"] < cutoff
    test_mask = measurements["timestamp"] >= cutoff

    labeled = measurements.loc[measurements["session_id"].notna()]
    if not labeled.empty:
        spans = labeled.groupby(["plug_id", "session_id"])["timestamp"].agg(["min", "max"])
        crossing = spans[(spans["min"] < cutoff) & (spans["max"] >= cutoff)].index
        if len(crossing) > 0:
            crossing_index = pd.MultiIndex.from_frame(
                measurements[["plug_id", "session_id"]]
            )
            is_crossing = crossing_index.isin(crossing)
            train_mask = train_mask & ~is_crossing
            test_mask = test_mask & ~is_crossing

    return train_mask, test_mask, cutoff


def baseline_power_scores(
    measurements: pd.DataFrame,
    power_threshold_w: float = 1_000.0,
) -> np.ndarray:
    """Physical baseline: active when charging power is above a fixed threshold."""
    return (
        measurements["charging_power_w"].fillna(0.0).to_numpy(dtype=float)
        > power_threshold_w
    ).astype(float)


def fit_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_negative_ratio: int = 5,
):
    """Train a transparent linear log-loss baseline with negative sampling."""
    X_fit, y_fit = _sample_training_data(X_train, y_train, max_negative_ratio)

    model = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            class_weight="balanced",
            loss="log_loss",
            max_iter=1_000,
            n_jobs=-1,
            random_state=42,
            tol=1e-3,
        ),
    )
    return model.fit(X_fit, y_fit)


def fit_hist_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_negative_ratio: int = 5,
):
    """Train the main tabular model with reproducible negative sampling."""
    X_fit, y_fit = _sample_training_data(X_train, y_train, max_negative_ratio)
    model = HistGradientBoostingClassifier(
        max_iter=60,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=0.01,
        class_weight="balanced",
        random_state=42,
    )
    return model.fit(X_fit, y_fit)


def predict_scores(model, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class scores for classifiers with different APIs."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        values = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-values))
    return model.predict(X).astype(float)
