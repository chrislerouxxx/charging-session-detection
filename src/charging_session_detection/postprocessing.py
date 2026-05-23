from __future__ import annotations

import numpy as np
import pandas as pd


def smooth_scores(
    measurements: pd.DataFrame,
    scores: np.ndarray,
    window_min: int = 3,
    centered: bool = False,
) -> np.ndarray:
    """Smooth scores independently per plug.

    The default is causal smoothing, suitable for online detection. Centered
    smoothing is available for offline reconstruction after the full series is
    observed.
    """
    work = measurements[["plug_id", "timestamp"]].copy()
    work["score"] = scores
    smoothed = (
        work.sort_values(["plug_id", "timestamp"])
        .groupby("plug_id", sort=False)["score"]
        .transform(
            lambda values: values.rolling(
                window=window_min,
                center=centered,
                min_periods=1,
            ).mean()
        )
    )
    return smoothed.reindex(work.index).to_numpy()


def extract_sessions_from_scores(
    measurements: pd.DataFrame,
    scores: np.ndarray,
    threshold: float = 0.5,
    min_duration_min: int = 3,
    merge_gap_min: int = 2,
    model_name: str = "model",
) -> pd.DataFrame:
    """Convert point-level scores into session intervals."""
    work = measurements[
        ["plug_id", "timestamp", "charging_power_w", "cumulative_energy_wh"]
    ].copy()
    work["score"] = scores
    work["active"] = work["score"] >= threshold

    sessions: list[dict[str, object]] = []
    predicted_id = 1

    for plug_id, group in work.groupby("plug_id", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        active = group["active"].to_numpy()
        intervals: list[tuple[int, int]] = []
        start: int | None = None

        for position, is_active in enumerate(active):
            if is_active and start is None:
                start = position
            elif not is_active and start is not None:
                intervals.append((start, position - 1))
                start = None

        if start is not None:
            intervals.append((start, len(group) - 1))

        intervals = [
            (start_pos, end_pos)
            for start_pos, end_pos in intervals
            if (end_pos - start_pos + 1) >= min_duration_min
        ]

        merged: list[tuple[int, int]] = []
        for start_pos, end_pos in intervals:
            if not merged:
                merged.append((start_pos, end_pos))
                continue

            previous_start, previous_end = merged[-1]
            gap_min = (
                group.loc[start_pos, "timestamp"] - group.loc[previous_end, "timestamp"]
            ).total_seconds() / 60.0 - 1.0
            if gap_min <= merge_gap_min:
                merged[-1] = (previous_start, end_pos)
            else:
                merged.append((start_pos, end_pos))

        for start_pos, end_pos in merged:
            segment = group.iloc[start_pos : end_pos + 1]
            power = segment["charging_power_w"].fillna(0.0)
            counter = segment["cumulative_energy_wh"].dropna()
            energy_counter_wh = float(counter.max()) if not counter.empty else np.nan
            energy_integrated_wh = float(power.sum() / 60.0)
            energy_estimated_wh = (
                energy_counter_wh if not np.isnan(energy_counter_wh) else energy_integrated_wh
            )

            sessions.append(
                {
                    "model": model_name,
                    "predicted_session_id": predicted_id,
                    "plug_id": plug_id,
                    "start": segment["timestamp"].iloc[0],
                    "end": segment["timestamp"].iloc[-1],
                    "duration_min": int(len(segment)),
                    "mean_score": float(segment["score"].mean()),
                    "energy_estimated_wh": energy_estimated_wh,
                    "energy_integrated_wh": energy_integrated_wh,
                    "energy_counter_wh": energy_counter_wh,
                }
            )
            predicted_id += 1

    return pd.DataFrame(sessions)


def extract_true_sessions(
    measurements: pd.DataFrame,
    session_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build session intervals from measurement labels, enriched by metadata."""
    labeled = measurements.loc[measurements["session_id"].notna()].copy()
    if labeled.empty:
        return pd.DataFrame(
            columns=[
                "plug_id",
                "session_id",
                "start",
                "end",
                "duration_min",
                "energy_wh",
                "energy_integrated_wh",
            ]
        )

    grouped = (
        labeled.groupby(["plug_id", "session_id"], observed=True)
        .agg(
            start=("timestamp", "min"),
            end=("timestamp", "max"),
            duration_min=("timestamp", "count"),
            energy_counter_wh=("cumulative_energy_wh", "max"),
            energy_integrated_wh=("charging_power_w", lambda values: values.fillna(0.0).sum() / 60.0),
        )
        .reset_index()
    )

    grouped["energy_wh"] = grouped["energy_counter_wh"]
    if session_data is not None and not session_data.empty:
        metadata = session_data[
            ["plug_id", "session_id", "arrival", "departure", "stay_min", "energy_wh"]
        ].rename(columns={"energy_wh": "official_energy_wh"})
        grouped = grouped.merge(metadata, on=["plug_id", "session_id"], how="left")
        grouped["energy_wh"] = grouped["official_energy_wh"].combine_first(
            grouped["energy_counter_wh"]
        )
        grouped["start"] = grouped["arrival"].combine_first(grouped["start"])
        grouped["end"] = grouped["departure"].combine_first(grouped["end"])
        grouped["duration_min"] = grouped["stay_min"].combine_first(grouped["duration_min"])

    return grouped[
        [
            "plug_id",
            "session_id",
            "start",
            "end",
            "duration_min",
            "energy_wh",
            "energy_integrated_wh",
        ]
    ].sort_values(["plug_id", "start"])
