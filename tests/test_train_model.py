import numpy as np
import pandas as pd

from train_model import FEATURE_COLUMNS, build_features


def test_build_features_uses_signed_yaw_and_expected_columns():
    data = pd.DataFrame(
        {
            "speed_km/h": [36.0, 36.0, 36.0, 36.0],
            "lateralAcceleration_m/s^2": [0.0, 2.0, -4.0, -6.0],
            "longitudinalAcceleration_m/s^2": [0.1, 0.2, 0.3, 0.4],
            # 2 rpm -> 0.209 rad/s; 4 rpm -> 0.419 rad/s; 6 rpm -> 0.628 rad/s.
            "yawvelocity_rpm": [2.0, -4.0, 6.0, -2.0],
        }
    )

    features, target, derived = build_features(data)

    assert features.columns.tolist() == FEATURE_COLUMNS
    assert features.loc[0, "yaw_rate_rad_s"] > 0
    assert features.loc[1, "yaw_rate_rad_s"] < 0
    assert derived.loc[1, "yaw_rate_rad_s"] < 0
    assert features["acceleration_rms_proxy_m_s2"].notna().all()
    assert target.tolist() == ["safe", "warning", "unsafe", "safe"]


def test_acceleration_rms_feature_is_not_named_as_sensor_vibration():
    data = pd.DataFrame(
        {
            "speed_km/h": [36.0, 36.0],
            "lateralAcceleration_m/s^2": [0.0, 1.0],
            "longitudinalAcceleration_m/s^2": [1.0, 1.0],
            "yawvelocity_rpm": [0.0, 1.0],
        }
    )

    features, _, _ = build_features(data)

    assert "acceleration_rms_proxy_m_s2" in features.columns
    assert "vibration_rms" not in features.columns
