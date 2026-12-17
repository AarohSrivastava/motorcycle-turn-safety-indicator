# Motorcycle Turn Safety Indicator

A prototype machine-learning application that classifies motorcycle cornering telemetry into **Safe**, **Warning**, and **Unsafe** categories.

> **Research prototype only.** This project is not a certified motorcycle safety system and must not be used to make real riding decisions. Its labels are generated from heuristic lateral-acceleration thresholds, not independently observed crashes or validated safety outcomes.

## Overview

The model uses four input features:

| Feature | Meaning |
|---|---|
| Speed (km/h) | Vehicle speed from the dataset or a manually entered prototype value |
| Yaw rate (rad/s) | Signed yaw-rate input; positive and negative values represent opposite turn directions |
| Lean-angle magnitude (degrees) | Lean-angle estimate derived from the dataset's lateral-acceleration column |
| Acceleration RMS proxy (m/s²) | 100-sample rolling RMS of resultant acceleration magnitude, derived from longitudinal acceleration and yaw-derived lateral acceleration |

The output is one of three prototype categories: `safe`, `warning`, or `unsafe`.

### Important measurement clarification

The current `Acceleration RMS proxy` is **calculated from the dataset**. It is not a direct vibration measurement, and this version of the GUI is not connected to a live vibration sensor or motorcycle IMU. Hardware integration is future work. The input is named as a proxy to avoid implying that sensor integration has already been completed.

## How the labels are generated

The target classes are created from estimated lateral acceleration:

\[
 a_{lat,est} = v\,|\omega|
\]

where speed is converted to metres per second and yaw rate to radians per second. The magnitude is divided by gravitational acceleration, \(g = 9.81\,m/s^2\), and compared with the prototype's heuristic thresholds:

| Estimated lateral acceleration | Prototype label |
|---|---|
| Up to and including 0.25 g | Safe |
| Greater than 0.25 g and up to 0.55 g | Warning |
| Greater than 0.55 g | Unsafe |

These thresholds are project heuristics. They should not be interpreted as universal motorcycle safety limits.

## Model

- Algorithm: Random Forest Classifier
- Trees: 300
- Maximum depth: 12
- Minimum samples per leaf: 10
- Class weighting: balanced
- Four input features listed above

Random Forest does not require feature standardisation, so the revised pipeline does not use the old `StandardScaler` artifact. The signed yaw-rate input is retained because the dataset contains both positive and negative turns; the target thresholds use lateral-acceleration magnitude.

## Repository structure

```text
Motorcycle_Turn_Safety_Indicator/
├── app.py
├── train_model.py
├── requirements.txt
├── requirements-dev.txt    # Optional test/notebook dependencies
├── README.md
├── .gitignore
├── data/
│   ├── README.md
│   └── raw/                 # Add authorised CSV locally; excluded from Git
├── models/
│   ├── risk_classifier.joblib
│   └── evaluation_metrics.json
└── notebooks/
    └── 01_model_walkthrough.ipynb
```

## Setup

Use Python 3.13. The main `requirements.txt` contains only runtime dependencies needed to launch the GUI. Optional testing and notebook dependencies are listed separately in `requirements-dev.txt`.

### 1. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To run the tests or open the walkthrough notebook, install the optional development dependencies as well:

```bash
python -m pip install -r requirements-dev.txt
```

### 3. Add the dataset

Put the authorised `India Endurance.csv` file at `data/raw/India Endurance.csv`. See `data/README.md` and verify permissions before sharing the dataset publicly.

### 4. Train the model

```bash
python train_model.py
```

This creates `models/risk_classifier.joblib` and `models/evaluation_metrics.json`.

### 5. Run the GUI

```bash
streamlit run app.py
```

The GUI currently accepts manually entered values. Live sensor acquisition and hardware integration are not included in this repository version.

## Evaluation

The training script evaluates the model using a **held-out contiguous-block split** rather than randomly distributing adjacent time-series rows between train and test. The current dataset contains one continuous telemetry run, so this evaluation is still an in-run diagnostic; it is not independent validation on a different lap, rider, motorcycle, or track.

The measured target is generated directly from the speed/yaw-derived lateral-acceleration heuristic. Consequently, high classification scores indicate that the Random Forest reproduces those heuristic labels on held-out blocks. They do not demonstrate real-world safety prediction accuracy.

Current held-out-block result: **99.60% accuracy on 2,000 rows** (1,479 Safe, 416 Unsafe, 105 Warning). The Warning-class precision, recall, and F1-score were each 0.962. These figures describe reproduction of the heuristic labels within this one telemetry run; they are not real-world safety-prediction metrics.

See [`models/evaluation_metrics.json`](models/evaluation_metrics.json) for the full confusion matrix, class report, and feature importances.

## Limitations and future work

- Validate on multiple independent laps, riders, motorcycles, and track conditions.
- Review and justify the warning/unsafe thresholds with domain experts and appropriate evidence.
- Integrate live IMU/sensor measurements and calculate acceleration/vibration features consistently with training.
- Add timestamp-aware preprocessing and robust handling of sensor noise, calibration, and missing readings.
- Compare the classifier against a direct threshold baseline and report per-class metrics, especially for the minority Warning class.
- Obtain permission before publishing team-owned code, datasets, hardware details, or research material.

## Acknowledgements and data provenance

Add the dataset's original source citation and required attribution here after confirming its provenance and licence. Do not assume that a dataset being available to a team means it can be redistributed in a public repository.

## Run the tests

First install the optional development dependencies (`python -m pip install -r requirements-dev.txt`), then run:

```bash
python -m pytest -v
```

The included tests check feature naming, signed yaw-rate handling, and the distinction between the dataset-derived acceleration RMS proxy and a direct vibration-sensor measurement.
