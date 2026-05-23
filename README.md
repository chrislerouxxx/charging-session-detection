# Charging Session Detection

Reproducible benchmark for detecting electric vehicle charging sessions from
minute-level charging-station measurements.

The project predicts charging activity at timestamp level, then rebuilds full
session intervals with start time, end time, duration, and delivered energy.

## Problem

Given raw charging-station time-series data, the goal is to detect charging
sessions and compare the reconstructed intervals with known session records.

```text
raw measurements
-> feature engineering
-> minute-level classification
-> score smoothing
-> session reconstruction
-> session-level evaluation
```

## Dataset

The benchmark uses the EPFL-DESL Level 3 EV Charging Dataset files stored in
`data/raw`:

- `Measurement_data.xlsx`: minute-level measurements for plugs `CCS1` and
  `CCS2`.
- `Session_data.xlsx`: session-level metadata and ground-truth sessions.

Rows without a session ID are kept as the negative class. Duplicate naive
timestamps from the autumn daylight-saving change are deduplicated per plug and
minute.

## Methods

The benchmark uses a chronological train/test split. The final 25 percent of the
timeline is held out for testing. Sessions crossing the cutoff are removed from
both sides to avoid partial-session leakage.

Models:

- `physical_power_rule`: active when charging power is above 1 kW.
- `logistic_regression`: linear log-loss classifier trained with deterministic
  negative downsampling.
- `hist_gradient_boosting`: scikit-learn gradient boosting model for tabular
  data.
- `hist_gradient_boosting_no_control_features`: ablation without `ctrl_t` and
  `ctrl_s`.

Post-processing:

- causal smoothing for online detection
- centered smoothing for offline reconstruction
- minimum-duration filtering
- merging of short gaps between positive intervals

## Results

Reported command:

```powershell
python scripts/run_benchmark.py --compare-smoothing
```

Benchmark setup:

- chronological test fraction: 25 percent
- cutoff timestamp: `2023-03-14 18:45:00`
- true test sessions: 702
- minimum duration: 3 minutes
- merged gap limit: 2 minutes
- primary session matching: IoU >= 0.5

| model | smoothing | point F1 | session F1 @0.5 | session F1 @0.1 | start error | end error | energy error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| physical_power_rule | none | 0.9945 | 0.9900 | 0.9914 | 0.38 min | 0.29 min | 51.6 Wh |
| logistic_regression | causal | 0.9693 | 0.9878 | 0.9907 | 1.27 min | 1.10 min | 98.5 Wh |
| logistic_regression | centered | 0.9998 | 0.9892 | 0.9907 | 0.29 min | 0.15 min | 98.4 Wh |
| hist_gradient_boosting | causal | 0.9694 | 0.9878 | 0.9907 | 1.26 min | 1.10 min | 98.5 Wh |
| hist_gradient_boosting | centered | 0.9999 | 0.9892 | 0.9907 | 0.29 min | 0.15 min | 98.4 Wh |
| hist_gradient_boosting_no_control_features | causal | 0.9694 | 0.9878 | 0.9907 | 1.26 min | 1.10 min | 98.5 Wh |
| hist_gradient_boosting_no_control_features | centered | 0.9999 | 0.9892 | 0.9907 | 0.29 min | 0.15 min | 98.4 Wh |

Key findings:

- The physical threshold baseline is already strong on this clean station data.
- Centered smoothing improves point-level and boundary metrics, but uses future
  scores.
- Causal smoothing is more realistic for online detection and shows the expected
  boundary delay.
- Removing `ctrl_t` and `ctrl_s` does not change the gradient-boosting results
  on this split.

![Detected charging session example](reports/figures/example_detected_sessions.png)

Generated files:

- `reports/tables/benchmark_metrics.csv`
- `reports/predictions/detected_sessions_*.csv`
- `reports/figures/example_detected_sessions.png`

## Project Structure

```text
charging-session-detection/
|-- data/
|   |-- README.md
|   `-- raw/
|       |-- Measurement_data.xlsx
|       `-- Session_data.xlsx
|-- notebooks/
|   `-- 01_exploration_and_benchmark.ipynb
|-- reports/
|   |-- figures/
|   |-- predictions/
|   `-- tables/
|-- scripts/
|   `-- run_benchmark.py
|-- src/
|   `-- charging_session_detection/
|       |-- data_loading.py
|       |-- evaluation.py
|       |-- features.py
|       |-- models.py
|       `-- postprocessing.py
|-- tests/
|   `-- test_postprocessing.py
|-- .gitignore
|-- LICENSE
|-- pyproject.toml
|-- README.md
`-- requirements.txt
```

## Quickstart

Create an environment and install the project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

Run the full benchmark:

```powershell
python scripts/run_benchmark.py --compare-smoothing
```

Run with causal smoothing only:

```powershell
python scripts/run_benchmark.py
```

Run with centered offline smoothing only:

```powershell
python scripts/run_benchmark.py --centered-smoothing
```

Run tests:

```powershell
pip install -e ".[dev]"
pytest
```

Use custom paths:

```powershell
python scripts/run_benchmark.py `
  --measurement-path data/raw/Measurement_data.xlsx `
  --session-path data/raw/Session_data.xlsx `
  --output-dir reports
```

## Limitations

- The data comes from one charging station with two CCS plugs.
- The data is cleaner than many telematics or smart-meter sources.
- Some telemetry fields may be unavailable or delayed in production.
- The benchmark uses one chronological split. Walk-forward validation would be
  stronger.

## Next Steps

- Add walk-forward validation.
- Add robustness tests with synthetic dropouts and noisy power.
- Test more feature-set ablations.
- Validate on another charging station or data source.
