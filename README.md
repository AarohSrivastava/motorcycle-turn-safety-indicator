# Motorcycle Turn Safety Indicator

A prototype machine-learning application that classifies motorcycle cornering telemetry into **Safe**, **Warning**, and **Unsafe** categories.

> **Research prototype only.** This project is not a certified motorcycle safety system and must not be used to make real riding decisions. Its labels are generated from heuristic lateral-acceleration thresholds, not from independently observed crashes or validated safety outcomes.

## Overview

The application uses four input features:

| Feature | Description |
|---|---|
| **Speed (km/h)** | Vehicle speed from the dataset or a manually entered value in the prototype GUI. |
| **Yaw rate (rad/s)** | Signed yaw-rate input. Positive and negative values represent opposite turning directions. |
| **Lean-angle magnitude (degrees)** | A dataset-derived feature calculated from the lateral-acceleration column. |
| **Acceleration RMS proxy (m/s²)** | A 100-sample rolling RMS of resultant acceleration magnitude, derived from longitudinal acceleration and yaw-rate-estimated lateral acceleration. |

The model returns one of three prototype categories: `safe`, `warning`, or `unsafe`.

### Measurement clarification

The **Acceleration RMS proxy** is calculated from the dataset. It is not a direct vibration measurement, and this version of the GUI is not connected to a live vibration sensor or motorcycle IMU. Live sensor acquisition and hardware integration are future work. The feature is deliberately named a *proxy* so that it is not mistaken for a measurement from a dedicated vibration sensor.

## How the target labels are generated

The target classes are derived from estimated lateral acceleration:

\[
 a_{\text{lat,est}} = v\lvert\omega\rvert
\]

where:

- \(v\) is vehicle speed in metres per second (m/s),
- \(\omega\) is yaw rate in radians per second (rad/s), and
- \(a_{\text{lat,est}}\) is estimated lateral acceleration in m/s².

The estimated lateral acceleration is compared with gravitational acceleration, \(g = 9.81\;\text{m/s}^2\), using the following project-specific thresholds:

| Estimated lateral acceleration | Prototype label |
|---|---|
| \(a_{\text{lat,est}}/g \leq 0.25\) | **Safe** |
| \(0.25 < a_{\text{lat,est}}/g \leq 0.55\) | **Warning** |
| \(a_{\text{lat,est}}/g > 0.55\) | **Unsafe** |

These thresholds are heuristics used to create labels for this prototype. They are not universal motorcycle safety limits and have not been validated as rider-safety criteria.

## Model

- **Algorithm:** Random Forest Classifier
- **Number of trees:** 300
- **Maximum depth:** 12
- **Minimum samples per leaf:** 10
- **Class weighting:** `balanced`
- **Input features:** The four features listed in the Overview section

Random Forest does not require feature standardisation, so the current pipeline does not use the earlier `StandardScaler` artifact. Signed yaw rate is retained as a model input to preserve turn direction. The target-label calculation uses the magnitude of yaw rate because the heuristic is based on lateral-acceleration magnitude.

## Repository structure

```text
Motorcycle_Turn_Safety_Indicator/
├── app.py
├── train_model.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── .gitignore
├── data/
│   ├── README.md
│   └── raw/                 # Add an authorised dataset copy locally; excluded from Git
├── models/
│   ├── risk_classifier.joblib
│   └── evaluation_metrics.json
├── notebooks/
│   └── 01_model_walkthrough.ipynb
└── tests/
    ├── conftest.py
    └── test_train_model.py
```

## Setup and usage

**Python 3.13** is the version used to prepare and test this repository.

### 1. Clone the repository

```bash
git clone https://github.com/AarohSrivastava/motorcycle-turn-safety-indicator.git
cd motorcycle-turn-safety-indicator
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 3. Install runtime dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add the dataset locally (training only)

The dataset is not included in this repository. To retrain the model, place an authorised copy named `India Endurance.csv` at:

```text
data/raw/India Endurance.csv
```

See [`data/README.md`](data/README.md) for the dataset handling note. Confirm that your copy may be used for your intended purpose before using or sharing it.

### 5. Train the model

```bash
python train_model.py
```

The training script saves the trained model and evaluation report under `models/`.

### 6. Run the application

```bash
python -m streamlit run app.py
```

The GUI currently accepts manually entered values. It does not acquire live readings from motorcycle sensors.

## Evaluation

The training script evaluates the classifier using a **held-out contiguous-block split**, rather than randomly distributing adjacent time-series rows between the training and test sets. The available dataset represents one continuous telemetry run, so this evaluation is an in-run diagnostic. It is not independent validation on a different lap, rider, motorcycle, or track.

The target labels are generated from the speed/yaw-rate lateral-acceleration heuristic described above. Therefore, a high classification score indicates that the Random Forest reproduces those heuristic labels on held-out portions of this telemetry run. It does **not** demonstrate real-world safety-prediction accuracy.

The current held-out-block evaluation reports:

- **Accuracy:** 99.60%
- **Test observations:** 2,000
- **Class distribution:** 1,479 Safe, 416 Unsafe, and 105 Warning
- **Warning-class precision:** 0.962
- **Warning-class recall:** 0.962
- **Warning-class F1-score:** 0.962

These results describe agreement with the heuristic labels within one telemetry run. They should not be interpreted as evidence that the system can predict crashes or guarantee safe riding. See [`models/evaluation_metrics.json`](models/evaluation_metrics.json) for the full confusion matrix, classification report, and feature importances.

## Limitations and future work

- Evaluate on multiple independent laps, riders, motorcycles, and track conditions.
- Review and justify the Warning and Unsafe thresholds using appropriate domain expertise and evidence.
- Integrate live IMU and other sensor measurements, ensuring that runtime feature calculations match the training pipeline.
- Add timestamp-aware preprocessing and robust handling of sensor noise, calibration, and missing readings.
- Compare the classifier with a direct threshold baseline and report per-class metrics, particularly for the minority Warning class.
- Validate the system independently before considering any real-world use.

## Dataset and attribution

The `India Endurance.csv` dataset is **not distributed in this repository**. It was supplied to the project team for development, and the project does not grant permission to redistribute it. The original provider, licence terms, and formal citation have not been independently verified from the materials currently available for this repository. Anyone wishing to use the dataset should obtain it from its original provider or another authorised source, review the applicable terms, and provide the required attribution.

## Running the tests

Install the optional development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run the automated tests:

```bash
python -m pytest -v
```

The included tests cover signed yaw-rate handling, the expected feature columns, and the distinction between the dataset-derived acceleration RMS proxy and a direct vibration-sensor measurement.

## Acknowledgements

The project was developed as part of the MotoManipal Machine Learning Subsystem. The dataset itself is not included in this repository.
