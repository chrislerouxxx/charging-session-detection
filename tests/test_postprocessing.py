import numpy as np
import pandas as pd

from charging_session_detection.postprocessing import extract_sessions_from_scores


def test_extract_sessions_filters_short_runs():
    measurements = pd.DataFrame(
        {
            "plug_id": ["CCS1"] * 5,
            "timestamp": pd.date_range("2023-01-01", periods=5, freq="min"),
            "charging_power_w": [0, 1500, 1600, 0, 0],
            "cumulative_energy_wh": [0, 25, 50, 50, 50],
        }
    )
    scores = np.array([0.0, 0.9, 0.8, 0.0, 0.0])

    sessions = extract_sessions_from_scores(
        measurements,
        scores,
        threshold=0.5,
        min_duration_min=3,
        merge_gap_min=0,
    )

    assert sessions.empty


def test_extract_sessions_merges_short_gaps():
    measurements = pd.DataFrame(
        {
            "plug_id": ["CCS1"] * 5,
            "timestamp": pd.date_range("2023-01-01", periods=5, freq="min"),
            "charging_power_w": [1200, 1300, 0, 1400, 1500],
            "cumulative_energy_wh": [20, 40, 40, 65, 90],
        }
    )
    scores = np.array([0.8, 0.8, 0.1, 0.9, 0.9])

    sessions = extract_sessions_from_scores(
        measurements,
        scores,
        threshold=0.5,
        min_duration_min=2,
        merge_gap_min=1,
    )

    assert len(sessions) == 1
    assert sessions.loc[0, "duration_min"] == 5
    assert sessions.loc[0, "energy_estimated_wh"] == 90.0
