from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from charging_session_detection.data_loading import load_measurements, load_sessions
from charging_session_detection.evaluation import (
    point_level_metrics,
    session_level_metrics_at_thresholds,
)
from charging_session_detection.features import (
    CONTROL_FEATURE_COLUMNS,
    build_features,
    build_target,
)
from charging_session_detection.models import (
    baseline_power_scores,
    chronological_train_test_split,
    fit_hist_gradient_boosting,
    fit_logistic_regression,
    predict_scores,
)
from charging_session_detection.postprocessing import (
    extract_sessions_from_scores,
    extract_true_sessions,
    smooth_scores,
)


def project_path(path: str | Path) -> Path:
    """Return a path relative to the project root when needed."""
    path = Path(path)
    if path.is_absolute():
        return path
    return ROOT / path


def evaluate_scores(
    model_name: str,
    measurements_test: pd.DataFrame,
    y_test: pd.Series,
    scores,
    true_sessions: pd.DataFrame,
    score_threshold: float,
    smooth_window_min: int,
    centered_smoothing: bool,
    smoothing_mode: str,
    min_duration_min: int,
    merge_gap_min: int,
) -> tuple[dict[str, float], pd.DataFrame, object]:
    final_scores = scores
    if smooth_window_min > 1:
        final_scores = smooth_scores(
            measurements_test,
            scores,
            window_min=smooth_window_min,
            centered=centered_smoothing,
        )

    point_metrics = point_level_metrics(y_test, final_scores, threshold=score_threshold)
    predicted_sessions = extract_sessions_from_scores(
        measurements_test,
        final_scores,
        threshold=score_threshold,
        min_duration_min=min_duration_min,
        merge_gap_min=merge_gap_min,
        model_name=model_name,
    )
    session_metrics = session_level_metrics_at_thresholds(true_sessions, predicted_sessions)

    row = {"model": model_name, "smoothing_mode": smoothing_mode}
    row.update(point_metrics)
    row.update(session_metrics)
    return row, predicted_sessions, final_scores


def plot_example(
    measurements_test: pd.DataFrame,
    score_by_model: dict[str, object],
    true_sessions: pd.DataFrame,
    predicted_sessions: dict[str, pd.DataFrame],
    output_path: Path,
) -> None:
    if true_sessions.empty or not score_by_model:
        return

    preferred_keys = [
        "physical_power_rule",
        "logistic_regression_causal",
        "logistic_regression",
        "hist_gradient_boosting_causal",
        "hist_gradient_boosting_centered",
        "hist_gradient_boosting",
    ]
    display_keys = [key for key in preferred_keys if key in score_by_model]
    if not display_keys:
        display_keys = list(score_by_model)[:4]

    example = true_sessions.sort_values("duration_min", ascending=False).iloc[0]
    plug_id = example["plug_id"]
    start = example["start"] - pd.Timedelta(minutes=30)
    end = example["end"] + pd.Timedelta(minutes=30)
    mask = (
        (measurements_test["plug_id"] == plug_id)
        & (measurements_test["timestamp"] >= start)
        & (measurements_test["timestamp"] <= end)
    )
    segment = measurements_test.loc[mask].copy()
    if segment.empty:
        return

    fig, ax_power = plt.subplots(figsize=(12, 5))
    ax_score = ax_power.twinx()

    ax_power.plot(
        segment["timestamp"],
        segment["charging_power_w"].fillna(0.0) / 1_000.0,
        color="#1f77b4",
        linewidth=1.6,
        label="Charging power (kW)",
    )
    ax_score.step(
        segment["timestamp"],
        segment["is_charging_session"],
        where="post",
        color="#2ca02c",
        alpha=0.9,
        linewidth=1.2,
        label="Ground truth",
    )

    labels = {
        "physical_power_rule": "physical rule",
        "logistic_regression_causal": "logistic causal",
        "logistic_regression": "logistic",
        "hist_gradient_boosting_causal": "HGB causal",
        "hist_gradient_boosting_centered": "HGB centered",
        "hist_gradient_boosting": "HGB",
    }
    for model_name in display_keys:
        scores = score_by_model[model_name]
        score_series = pd.Series(scores, index=measurements_test.index)
        ax_score.plot(
            segment["timestamp"],
            score_series.loc[segment.index],
            linewidth=1.2,
            alpha=0.8,
            label=labels.get(model_name, model_name),
        )

    ax_power.axvspan(example["start"], example["end"] + pd.Timedelta(minutes=1), color="#2ca02c", alpha=0.12)
    for model_name in display_keys:
        sessions = predicted_sessions.get(model_name)
        if sessions is None:
            continue
        overlapping = sessions[
            (sessions["plug_id"] == plug_id)
            & (sessions["end"] >= start)
            & (sessions["start"] <= end)
        ]
        for _, row in overlapping.iterrows():
            ax_power.axvspan(row["start"], row["end"] + pd.Timedelta(minutes=1), color="#ff7f0e", alpha=0.08)

    ax_score.axhline(0.5, color="#444444", linewidth=0.9, linestyle="--", alpha=0.7)
    ax_power.set_title(f"Detected charging session example ({plug_id})")
    ax_power.set_ylabel("Power (kW)")
    ax_score.set_ylabel("Label / score")
    ax_score.set_ylim(-0.05, 1.05)
    ax_power.set_xlabel("Timestamp")

    lines_power, labels_power = ax_power.get_legend_handles_labels()
    lines_score, labels_score = ax_score.get_legend_handles_labels()
    ax_power.legend(
        lines_power + lines_score,
        labels_power + labels_score,
        loc="upper right",
        fontsize=9,
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the charging-session benchmark.")
    parser.add_argument("--measurement-path", default="data/raw/Measurement_data.xlsx")
    parser.add_argument("--session-path", default="data/raw/Session_data.xlsx")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--power-threshold-w", type=float, default=1_000.0)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--smooth-window-min", type=int, default=3)
    parser.add_argument(
        "--centered-smoothing",
        action="store_true",
        help="Use centered offline smoothing instead of causal smoothing.",
    )
    parser.add_argument(
        "--compare-smoothing",
        action="store_true",
        help="Evaluate both causal and centered smoothing without retraining models.",
    )
    parser.add_argument("--min-duration-min", type=int, default=3)
    parser.add_argument("--merge-gap-min", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = project_path(args.output_dir)
    tables_dir = output_dir / "tables"
    predictions_dir = output_dir / "predictions"
    figures_dir = output_dir / "figures"
    for path in (tables_dir, predictions_dir, figures_dir):
        path.mkdir(parents=True, exist_ok=True)

    measurements = load_measurements(project_path(args.measurement_path))
    sessions = load_sessions(project_path(args.session_path))
    X = build_features(measurements)
    y = build_target(measurements)

    train_mask, test_mask, cutoff = chronological_train_test_split(
        measurements,
        test_fraction=args.test_fraction,
    )
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]
    X_no_control = X.drop(columns=CONTROL_FEATURE_COLUMNS)
    X_train_no_control = X_no_control.loc[train_mask]
    X_test_no_control = X_no_control.loc[test_mask]
    measurements_test = measurements.loc[test_mask].copy()
    true_sessions = extract_true_sessions(measurements_test, session_data=sessions)

    rows: list[dict[str, float]] = []
    predicted_by_model: dict[str, pd.DataFrame] = {}
    score_by_model: dict[str, object] = {}
    if args.compare_smoothing:
        smoothing_modes = [("causal", False), ("centered", True)]
    elif args.centered_smoothing:
        smoothing_modes = [("centered", True)]
    else:
        smoothing_modes = [("causal", False)]

    baseline_scores = baseline_power_scores(
        measurements_test,
        power_threshold_w=args.power_threshold_w,
    )
    row, predicted_sessions, final_scores = evaluate_scores(
        "physical_power_rule",
        measurements_test,
        y_test,
        baseline_scores,
        true_sessions,
        score_threshold=args.score_threshold,
        smooth_window_min=1,
        centered_smoothing=False,
        smoothing_mode="none",
        min_duration_min=args.min_duration_min,
        merge_gap_min=args.merge_gap_min,
    )
    row["cutoff_timestamp"] = cutoff
    rows.append(row)
    predicted_by_model["physical_power_rule"] = predicted_sessions
    score_by_model["physical_power_rule"] = final_scores

    logistic_model = fit_logistic_regression(X_train, y_train)
    logistic_scores = predict_scores(logistic_model, X_test)
    for smoothing_mode, centered_smoothing in smoothing_modes:
        row, predicted_sessions, final_scores = evaluate_scores(
            "logistic_regression",
            measurements_test,
            y_test,
            logistic_scores,
            true_sessions,
            score_threshold=args.score_threshold,
            smooth_window_min=args.smooth_window_min,
            centered_smoothing=centered_smoothing,
            smoothing_mode=smoothing_mode,
            min_duration_min=args.min_duration_min,
            merge_gap_min=args.merge_gap_min,
        )
        row["cutoff_timestamp"] = cutoff
        rows.append(row)
        key = (
            f"logistic_regression_{smoothing_mode}"
            if len(smoothing_modes) > 1
            else "logistic_regression"
        )
        predicted_by_model[key] = predicted_sessions
        score_by_model[key] = final_scores

    model = fit_hist_gradient_boosting(X_train, y_train)
    hgb_scores = predict_scores(model, X_test)
    for smoothing_mode, centered_smoothing in smoothing_modes:
        row, predicted_sessions, final_scores = evaluate_scores(
            "hist_gradient_boosting",
            measurements_test,
            y_test,
            hgb_scores,
            true_sessions,
            score_threshold=args.score_threshold,
            smooth_window_min=args.smooth_window_min,
            centered_smoothing=centered_smoothing,
            smoothing_mode=smoothing_mode,
            min_duration_min=args.min_duration_min,
            merge_gap_min=args.merge_gap_min,
        )
        row["cutoff_timestamp"] = cutoff
        rows.append(row)
        key = (
            f"hist_gradient_boosting_{smoothing_mode}"
            if len(smoothing_modes) > 1
            else "hist_gradient_boosting"
        )
        predicted_by_model[key] = predicted_sessions
        score_by_model[key] = final_scores

    no_control_model = fit_hist_gradient_boosting(X_train_no_control, y_train)
    no_control_scores = predict_scores(no_control_model, X_test_no_control)
    for smoothing_mode, centered_smoothing in smoothing_modes:
        row, predicted_sessions, final_scores = evaluate_scores(
            "hist_gradient_boosting_no_control_features",
            measurements_test,
            y_test,
            no_control_scores,
            true_sessions,
            score_threshold=args.score_threshold,
            smooth_window_min=args.smooth_window_min,
            centered_smoothing=centered_smoothing,
            smoothing_mode=smoothing_mode,
            min_duration_min=args.min_duration_min,
            merge_gap_min=args.merge_gap_min,
        )
        row["cutoff_timestamp"] = cutoff
        rows.append(row)
        key = (
            f"hist_gradient_boosting_no_control_features_{smoothing_mode}"
            if len(smoothing_modes) > 1
            else "hist_gradient_boosting_no_control_features"
        )
        predicted_by_model[key] = predicted_sessions
        score_by_model[key] = final_scores

    metrics = pd.DataFrame(rows)
    metrics.to_csv(tables_dir / "benchmark_metrics.csv", index=False)

    for model_name, sessions_df in predicted_by_model.items():
        sessions_df.to_csv(
            predictions_dir / f"detected_sessions_{model_name}.csv",
            index=False,
        )

    plot_example(
        measurements_test,
        score_by_model,
        true_sessions,
        predicted_by_model,
        figures_dir / "example_detected_sessions.png",
    )

    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
