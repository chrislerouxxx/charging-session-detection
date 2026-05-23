from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


ONE_MINUTE = pd.Timedelta(minutes=1)


def point_level_metrics(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification metrics at minute level."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "point_accuracy": float(accuracy_score(y_true, y_pred)),
        "point_precision": float(precision),
        "point_recall": float(recall),
        "point_f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _interval_duration_min(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return max(0.0, (end + ONE_MINUTE - start).total_seconds() / 60.0)


def _overlap_min(
    start_a: pd.Timestamp,
    end_a: pd.Timestamp,
    start_b: pd.Timestamp,
    end_b: pd.Timestamp,
) -> float:
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a + ONE_MINUTE, end_b + ONE_MINUTE)
    return max(0.0, (overlap_end - overlap_start).total_seconds() / 60.0)


def match_sessions(
    true_sessions: pd.DataFrame,
    predicted_sessions: pd.DataFrame,
    iou_threshold: float = 0.1,
) -> pd.DataFrame:
    """Greedily match predicted and true sessions using temporal IoU per plug."""
    candidates: list[dict[str, object]] = []

    for plug_id, true_group in true_sessions.groupby("plug_id", sort=False):
        predicted_group = predicted_sessions[predicted_sessions["plug_id"] == plug_id]
        if predicted_group.empty:
            continue

        true_records = list(
            true_group.sort_values("start")
            .reset_index(names="true_index")
            .itertuples(index=False)
        )
        predicted_records = list(
            predicted_group.sort_values("start")
            .reset_index(names="predicted_index")
            .itertuples(index=False)
        )

        predicted_start = 0
        for true_row in true_records:
            while (
                predicted_start < len(predicted_records)
                and predicted_records[predicted_start].end < true_row.start
            ):
                predicted_start += 1

            true_duration = _interval_duration_min(true_row.start, true_row.end)
            predicted_position = predicted_start
            while predicted_position < len(predicted_records):
                pred_row = predicted_records[predicted_position]
                if pred_row.start > true_row.end:
                    break

                pred_duration = _interval_duration_min(pred_row.start, pred_row.end)
                overlap = _overlap_min(
                    true_row.start,
                    true_row.end,
                    pred_row.start,
                    pred_row.end,
                )
                if overlap <= 0:
                    predicted_position += 1
                    continue

                union = true_duration + pred_duration - overlap
                iou = overlap / union if union > 0 else 0.0
                if iou >= iou_threshold:
                    candidates.append(
                        {
                            "true_index": true_row.true_index,
                            "predicted_index": pred_row.predicted_index,
                            "iou": iou,
                            "overlap_min": overlap,
                        }
                    )

                predicted_position += 1

    if not candidates:
        return pd.DataFrame(
            columns=["true_index", "predicted_index", "iou", "overlap_min"]
        )

    candidate_df = pd.DataFrame(candidates).sort_values("iou", ascending=False)
    used_true: set[int] = set()
    used_predicted: set[int] = set()
    matches: list[pd.Series] = []

    for _, candidate in candidate_df.iterrows():
        true_idx = int(candidate["true_index"])
        predicted_idx = int(candidate["predicted_index"])
        if true_idx in used_true or predicted_idx in used_predicted:
            continue
        used_true.add(true_idx)
        used_predicted.add(predicted_idx)
        matches.append(candidate)

    return pd.DataFrame(matches).reset_index(drop=True)


def session_level_metrics(
    true_sessions: pd.DataFrame,
    predicted_sessions: pd.DataFrame,
    iou_threshold: float = 0.1,
) -> dict[str, float]:
    """Compute detection and boundary metrics at session level."""
    matches = match_sessions(true_sessions, predicted_sessions, iou_threshold=iou_threshold)
    n_true = len(true_sessions)
    n_predicted = len(predicted_sessions)
    n_matched = len(matches)

    precision = n_matched / n_predicted if n_predicted else 0.0
    recall = n_matched / n_true if n_true else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0

    metrics: dict[str, float] = {
        "true_sessions": int(n_true),
        "predicted_sessions": int(n_predicted),
        "matched_sessions": int(n_matched),
        "session_precision": float(precision),
        "session_recall": float(recall),
        "session_f1": float(f1),
        "mean_temporal_iou": float(matches["iou"].mean()) if n_matched else 0.0,
        "mean_start_error_min": np.nan,
        "mean_end_error_min": np.nan,
        "mean_duration_error_min": np.nan,
        "mean_energy_error_wh": np.nan,
        "mean_energy_abs_pct_error": np.nan,
    }

    if n_matched == 0:
        return metrics

    start_errors: list[float] = []
    end_errors: list[float] = []
    duration_errors: list[float] = []
    energy_errors: list[float] = []
    energy_pct_errors: list[float] = []

    for _, match in matches.iterrows():
        true_row = true_sessions.loc[int(match["true_index"])]
        pred_row = predicted_sessions.loc[int(match["predicted_index"])]

        start_errors.append(
            abs((pred_row["start"] - true_row["start"]).total_seconds()) / 60.0
        )
        end_errors.append(abs((pred_row["end"] - true_row["end"]).total_seconds()) / 60.0)
        duration_errors.append(abs(pred_row["duration_min"] - true_row["duration_min"]))

        predicted_energy = pred_row.get(
            "energy_estimated_wh",
            pred_row.get("energy_integrated_wh", np.nan),
        )
        true_energy = true_row.get("energy_wh", np.nan)
        if pd.notna(predicted_energy) and pd.notna(true_energy):
            error = abs(float(predicted_energy) - float(true_energy))
            energy_errors.append(error)
            if float(true_energy) > 0:
                energy_pct_errors.append(error / float(true_energy))

    metrics.update(
        {
            "mean_start_error_min": float(np.mean(start_errors)),
            "mean_end_error_min": float(np.mean(end_errors)),
            "mean_duration_error_min": float(np.mean(duration_errors)),
            "mean_energy_error_wh": float(np.mean(energy_errors)) if energy_errors else np.nan,
            "mean_energy_abs_pct_error": (
                float(np.mean(energy_pct_errors)) if energy_pct_errors else np.nan
            ),
        }
    )
    return metrics


def session_level_metrics_at_thresholds(
    true_sessions: pd.DataFrame,
    predicted_sessions: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.1, 0.3, 0.5),
    primary_threshold: float = 0.5,
) -> dict[str, float]:
    """Report primary session metrics plus explicit IoU-threshold variants."""
    metrics = session_level_metrics(
        true_sessions,
        predicted_sessions,
        iou_threshold=primary_threshold,
    )

    for threshold in thresholds:
        threshold_metrics = session_level_metrics(
            true_sessions,
            predicted_sessions,
            iou_threshold=threshold,
        )
        suffix = str(threshold).replace(".", "_")
        for key, value in threshold_metrics.items():
            if key in {"true_sessions", "predicted_sessions"}:
                continue
            metrics[f"{key}_iou_{suffix}"] = value

    return metrics
