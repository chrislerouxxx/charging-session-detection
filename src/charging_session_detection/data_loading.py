from __future__ import annotations

from pathlib import Path

import pandas as pd


MEASUREMENT_COLUMNS = {
    "Date and time": "timestamp",
    "CCS": "plug_id",
    "Session": "session_id",
    "P (W)": "charging_power_w",
    "Pset (W)": "setpoint_power_w",
    "Preq (W)": "requested_power_w",
    "TotalCapacity": "total_capacity",
    "RemainingCapacity": "remaining_capacity",
    "BulkCapacity": "bulk_capacity",
    "Energy (Wh)": "cumulative_energy_wh",
    "SOC (%)": "soc_pct",
    "Ctrl_t (0 = False, 1 = True)": "ctrl_t",
    "Ctrl_s (0 = False, 1 = True)": "ctrl_s",
}

SESSION_COLUMNS = {
    "Session": "session_id",
    "CCS": "plug_id",
    "Arrival": "arrival",
    "Departure": "departure",
    "Stay (min)": "stay_min",
    "Energy (Wh)": "energy_wh",
    "Pmax (W)": "pmax_w",
    "Preq_max (W)": "requested_power_max_w",
    "Controlled session (0=False, 1=True)": "controlled_session",
    "TotalCapacity": "total_capacity",
    "BulkCapacity": "bulk_capacity",
    "SOC arrival": "soc_arrival_pct",
    "SOC departure": "soc_departure_pct",
    "Energy capacity (Wh)": "energy_capacity_wh",
}

MEASUREMENT_NUMERIC_COLUMNS = [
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


def load_measurements(path: str | Path) -> pd.DataFrame:
    """Load all measurement sheets and return a normalized time-series table.

    The workbook contains one sheet per plug. The loader keeps the complete
    minute grid, because rows without a session are the negative class.
    """
    workbook = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    frames: list[pd.DataFrame] = []

    for sheet_name, frame in workbook.items():
        normalized = frame.rename(columns=MEASUREMENT_COLUMNS).copy()
        if "plug_id" not in normalized.columns:
            normalized["plug_id"] = sheet_name
        frames.append(normalized)

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["plug_id"] = df["plug_id"].astype(str)
    df["session_id"] = pd.to_numeric(df["session_id"], errors="coerce").astype("Int64")

    for column in MEASUREMENT_NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # The autumn DST fallback produces duplicated naive timestamps. Duplicates
    # in this file are outside sessions; keep one row per plug/minute.
    df["_has_session"] = df["session_id"].notna().astype(int)
    df = (
        df.sort_values(["plug_id", "timestamp", "_has_session"])
        .drop_duplicates(["plug_id", "timestamp"], keep="last")
        .drop(columns="_has_session")
        .sort_values(["plug_id", "timestamp"])
        .reset_index(drop=True)
    )
    df["is_charging_session"] = df["session_id"].notna().astype(int)
    return df


def load_sessions(path: str | Path) -> pd.DataFrame:
    """Load session metadata with normalized column names."""
    df = pd.read_excel(path, sheet_name="Session_data", engine="openpyxl")
    df = df.rename(columns=SESSION_COLUMNS).copy()
    df["session_id"] = pd.to_numeric(df["session_id"], errors="coerce").astype("Int64")
    df["plug_id"] = df["plug_id"].astype(str)
    df["arrival"] = pd.to_datetime(df["arrival"])
    df["departure"] = pd.to_datetime(df["departure"])

    for column in df.columns:
        if column not in {"plug_id", "arrival", "departure"}:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df.sort_values(["plug_id", "arrival"]).reset_index(drop=True)
