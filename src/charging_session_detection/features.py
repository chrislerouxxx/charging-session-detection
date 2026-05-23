from __future__ import annotations

import numpy as np
import pandas as pd


SENSOR_COLUMNS = [
    "charging_power_w",
    "setpoint_power_w",
    "requested_power_w",
    "total_capacity",
    "remaining_capacity",
    "bulk_capacity",
    "cumulative_energy_wh",
    "soc_pct",
    "ctrl_t",
    "ctrl_s",
]

CONTROL_FEATURE_COLUMNS = ["ctrl_t", "ctrl_s"]

FEATURE_COLUMNS = [
    "charging_power_w",
    "requested_power_w",
    "setpoint_power_w",
    "power_lag_1",
    "power_lag_2",
    "power_lag_3",
    "rolling_mean_power_5min",
    "rolling_std_power_5min",
    "rolling_mean_power_15min",
    "delta_power_w",
    "delta_energy_wh",
    "delta_soc_pct",
    "cumulative_energy_wh",
    "soc_pct",
    "total_capacity",
    "remaining_capacity",
    "bulk_capacity",
    *CONTROL_FEATURE_COLUMNS,
    "hour_sin",
    "hour_cos",
    "weekday",
    "plug_ccs2",
]


def build_features(measurements: pd.DataFrame) -> pd.DataFrame:
    """Build numeric, non-leaking features for minute-level classification."""
    work = measurements.copy()
    for column in SENSOR_COLUMNS:
        work[column] = pd.to_numeric(work[column], errors="coerce").fillna(0.0)

    grouped = work.groupby("plug_id", sort=False)
    features = pd.DataFrame(index=work.index)
    features["charging_power_w"] = work["charging_power_w"]
    features["requested_power_w"] = work["requested_power_w"]
    features["setpoint_power_w"] = work["setpoint_power_w"]

    for lag in (1, 2, 3):
        features[f"power_lag_{lag}"] = (
            grouped["charging_power_w"].shift(lag).fillna(0.0)
        )

    features["rolling_mean_power_5min"] = grouped["charging_power_w"].transform(
        lambda values: values.rolling(window=5, min_periods=1).mean()
    )
    features["rolling_std_power_5min"] = grouped["charging_power_w"].transform(
        lambda values: values.rolling(window=5, min_periods=2).std()
    )
    features["rolling_mean_power_15min"] = grouped["charging_power_w"].transform(
        lambda values: values.rolling(window=15, min_periods=1).mean()
    )
    features["delta_power_w"] = grouped["charging_power_w"].diff().fillna(0.0)
    features["delta_energy_wh"] = (
        grouped["cumulative_energy_wh"].diff().fillna(0.0).clip(lower=0.0)
    )
    features["delta_soc_pct"] = grouped["soc_pct"].diff().fillna(0.0)

    for column in [
        "cumulative_energy_wh",
        "soc_pct",
        "total_capacity",
        "remaining_capacity",
        "bulk_capacity",
        "ctrl_t",
        "ctrl_s",
    ]:
        features[column] = work[column]

    hour = work["timestamp"].dt.hour + work["timestamp"].dt.minute / 60.0
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["weekday"] = work["timestamp"].dt.weekday.astype(float)
    features["plug_ccs2"] = work["plug_id"].str.upper().eq("CCS2").astype(float)

    return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0.0).fillna(0.0)


def build_target(measurements: pd.DataFrame) -> pd.Series:
    """Return the point-level ground-truth label from the dataset session ID."""
    return measurements["is_charging_session"].astype(int)
