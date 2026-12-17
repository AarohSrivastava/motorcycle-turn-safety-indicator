"""Train the motorcycle turn-safety classification prototype.

The current dataset contains one continuous telemetry run. Evaluation therefore
uses held-out contiguous blocks rather than a random row split. This is still
an in-run diagnostic, not independent validation on another lap or motorcycle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "raw" / "India Endurance.csv"
DEFAULT_MODEL_DIR = ROOT / "models"

GRAVITY_M_S2 = 9.81
ROLLING_WINDOW_SAMPLES = 100
WARNING_THRESHOLD_G = 0.25
UNSAFE_THRESHOLD_G = 0.55
BLOCK_SIZE_SAMPLES = 250
TEST_SIZE = 0.20
RANDOM_STATE = 21

FEATURE_COLUMNS = [
    "speed_km/h",
    "yaw_rate_rad_s",
    "lean_angle_deg",
    "acceleration_rms_proxy_m_s2",
]
REQUIRED_SOURCE_COLUMNS = [
    "speed_km/h",
    "lateralAcceleration_m/s^2",
    "longitudinalAcceleration_m/s^2",
    "yawvelocity_rpm",
]


def load_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load the multi-row-header India Endurance CSV used by the project."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place the authorised 'India Endurance.csv' file in data/raw/."
        )

    raw = pd.read_csv(csv_path, skiprows=75, header=None)
    if raw.shape[0] < 4:
        raise ValueError("The CSV does not contain the expected header and data rows.")

    column_names = [f"{raw.iloc[0, i]}_{raw.iloc[2, i]}" for i in range(raw.shape[1])]
    raw.columns = column_names
    data = raw.drop(index=[0, 1, 2]).reset_index(drop=True)
    data = data.dropna(axis=1, how="all")
    data = data.apply(pd.to_numeric, errors="coerce")

    missing_columns = [name for name in REQUIRED_SOURCE_COLUMNS if name not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    data = data.dropna(subset=REQUIRED_SOURCE_COLUMNS).reset_index(drop=True)
    if data.empty:
        raise ValueError("No usable rows remain after cleaning the dataset.")

    return data


def build_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build model inputs and heuristic target labels from source telemetry.

    The acceleration RMS proxy is derived from longitudinal acceleration and
    yaw-derived lateral acceleration. It is not a direct vibration-sensor
    measurement.
    """
    speed_kmh = data["speed_km/h"].astype(float)
    speed_m_s = speed_kmh / 3.6

    # Source is in rpm: rpm * 6 converts revolutions/minute to degrees/second.
    yaw_rate_rad_s = np.deg2rad(data["yawvelocity_rpm"].astype(float) * 6.0)

    # Estimate lateral acceleration from a_lat = speed * yaw_rate.
    lateral_accel_est_m_s2 = speed_m_s * yaw_rate_rad_s
    lateral_accel_g_abs = (lateral_accel_est_m_s2.abs() / GRAVITY_M_S2).clip(0, 1.5)

    # Lean angle is estimated from the dataset's lateral-acceleration column.
    lean_angle_deg = np.degrees(
        np.arctan(data["lateralAcceleration_m/s^2"].astype(float) / GRAVITY_M_S2)
    ).abs()

    # This is a rolling resultant-acceleration RMS proxy, not measured vibration.
    longitudinal_accel = data["longitudinalAcceleration_m/s^2"].astype(float)
    acceleration_magnitude = np.sqrt(
        longitudinal_accel.pow(2) + lateral_accel_est_m_s2.pow(2)
    )
    acceleration_rms_proxy = np.sqrt(
        acceleration_magnitude.pow(2).rolling(
            window=ROLLING_WINDOW_SAMPLES, min_periods=1
        ).mean()
    )

    features = pd.DataFrame(
        {
            "speed_km/h": speed_kmh,
            "yaw_rate_rad_s": yaw_rate_rad_s,
            "lean_angle_deg": lean_angle_deg,
            "acceleration_rms_proxy_m_s2": acceleration_rms_proxy,
        }
    )

    # Prototype heuristic labels: these are not independently observed safety outcomes.
    labels = np.select(
        [
            lateral_accel_g_abs > UNSAFE_THRESHOLD_G,
            lateral_accel_g_abs > WARNING_THRESHOLD_G,
        ],
        ["unsafe", "warning"],
        default="safe",
    )
    target = pd.Series(labels, name="risk_label")

    derived = pd.DataFrame(
        {
            "yaw_rate_rad_s": yaw_rate_rad_s,
            "lateral_accel_est_m_s2": lateral_accel_est_m_s2,
            "lateral_accel_g_abs": lateral_accel_g_abs,
            "acceleration_rms_proxy_m_s2": acceleration_rms_proxy,
        }
    )

    features = features.replace([np.inf, -np.inf], np.nan)
    valid_rows = features.notna().all(axis=1) & target.notna()
    return features.loc[valid_rows].reset_index(drop=True), target.loc[valid_rows].reset_index(drop=True), derived.loc[valid_rows].reset_index(drop=True)


def make_classifier() -> RandomForestClassifier:
    """Return the Random Forest configuration used by the prototype."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def evaluate_block_holdout(
    features: pd.DataFrame,
    target: pd.Series,
    block_size: int = BLOCK_SIZE_SAMPLES,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], RandomForestClassifier]:
    """Evaluate on held-out contiguous blocks to reduce adjacent-row mixing."""
    if len(features) != len(target):
        raise ValueError("Features and target must contain the same number of rows.")

    groups = np.arange(len(features)) // block_size
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_indices, test_indices = next(splitter.split(features, target, groups=groups))

    y_train = target.iloc[train_indices]
    y_test = target.iloc[test_indices]
    if set(y_train.unique()) != set(target.unique()):
        raise ValueError("The training partition is missing one or more classes. Adjust the block split.")
    if set(y_test.unique()) != set(target.unique()):
        raise ValueError("The test partition is missing one or more classes. Adjust the block split.")

    evaluation_model = make_classifier()
    evaluation_model.fit(features.iloc[train_indices], y_train)
    predictions = evaluation_model.predict(features.iloc[test_indices])
    class_order = list(evaluation_model.classes_)

    report = classification_report(
        y_test,
        predictions,
        labels=class_order,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=class_order)

    metrics: dict[str, Any] = {
        "evaluation_type": "held-out contiguous blocks from one continuous dataset run",
        "block_size_samples": block_size,
        "test_fraction": test_size,
        "random_state": random_state,
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "test_class_support": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "accuracy": float(accuracy_score(y_test, predictions)),
        "class_order": class_order,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }
    return metrics, evaluation_model


def train_and_save(dataset_path: Path | str, model_dir: Path | str) -> dict[str, Any]:
    data = load_dataset(dataset_path)
    features, target, _ = build_features(data)

    metrics, _ = evaluate_block_holdout(features, target)

    # Refit the deployable artifact on all available rows after evaluation.
    final_model = make_classifier()
    final_model.fit(features, target)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "classes": [str(value) for value in final_model.classes_],
        "description": (
            "Random Forest prototype trained on heuristic risk labels. "
            "Not validated as a real-world motorcycle safety predictor."
        ),
    }
    joblib.dump(model_bundle, model_dir / "risk_classifier.joblib")

    metrics["dataset_rows"] = int(len(features))
    metrics["class_distribution"] = {
        str(k): int(v) for k, v in target.value_counts().items()
    }
    metrics["feature_importances"] = {
        name: float(value)
        for name, value in zip(FEATURE_COLUMNS, final_model.feature_importances_)
    }
    metrics["notes"] = [
        "Labels are generated from heuristic lateral-acceleration thresholds, not independently observed crash or safety outcomes.",
        "The dataset contains one continuous run; held-out blocks are not independent laps or independent vehicle trials.",
        "The acceleration RMS input is dataset-derived and is not a live vibration-sensor measurement.",
    ]
    (model_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the motorcycle turn-safety prototype.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    metrics = train_and_save(args.dataset, args.model_dir)
    print(f"Saved model to: {args.model_dir / 'risk_classifier.joblib'}")
    print(f"Block-holdout accuracy: {metrics['accuracy']:.4%}")
    print("Test support:", metrics["test_class_support"])
    print("Classification report:")
    for label in metrics["class_order"]:
        row = metrics["classification_report"][label]
        print(
            f"  {label:8s} precision={row['precision']:.3f} "
            f"recall={row['recall']:.3f} f1={row['f1-score']:.3f} "
            f"support={int(row['support'])}"
        )


if __name__ == "__main__":
    main()
