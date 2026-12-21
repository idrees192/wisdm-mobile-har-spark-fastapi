"""Integration tests for FastAPI endpoints (/ , /api/health, /api/metrics, /api/predict, /api/predict-csv)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app import app
from backend.features import SAMPLING_HZ, WINDOW_SIZE

client = TestClient(app)
ROOT = Path(__file__).resolve().parent.parent


def _synthetic_walking_series(n_samples: int = 100, seed: int = 11):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / SAMPLING_HZ
    acc = [
        {
            "x": float(2.0 + 2.6 * np.sin(2 * np.pi * 1.85 * ti) + 0.4 * rng.normal()),
            "y": float(-9.3 + 2.8 * np.sin(2 * np.pi * 1.85 * ti + 0.5) + 0.4 * rng.normal()),
            "z": float(1.6 + 2.2 * np.cos(2 * np.pi * 1.85 * ti) + 0.35 * rng.normal()),
        }
        for ti in t
    ]
    gyr = [
        {
            "x": float(0.04 + 1.3 * np.sin(2 * np.pi * 1.85 * ti) + 0.15 * rng.normal()),
            "y": float(-0.05 + 0.9 * np.cos(2 * np.pi * 1.85 * ti) + 0.15 * rng.normal()),
            "z": float(0.03 + 1.1 * np.sin(2 * np.pi * 0.92 * ti) + 0.12 * rng.normal()),
        }
        for ti in t
    ]
    return acc, gyr


def test_root_serves_frontend_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Mobile Human Activity Recognition" in resp.text


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["num_features"] == 72
    assert len(data["classes"]) == 5


def test_metrics_matches_artifact_file_exactly():
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    expected = json.loads((ROOT / "artifacts" / "metrics_summary.json").read_text(encoding="utf-8"))
    assert resp.json() == expected


def test_predict_live_window_and_flip_invariance():
    acc, gyr = _synthetic_walking_series(WINDOW_SIZE, seed=42)
    r1 = client.post("/api/predict", json={"accel": acc, "gyro": gyr})
    assert r1.status_code == 200
    d1 = r1.json()
    assert set(d1.keys()) == {"predicted_activity", "confidence", "probabilities", "inference_ms"}
    assert d1["predicted_activity"] in {"Walking", "Jogging", "Stairs", "Sitting", "Standing"}
    assert 0.0 <= d1["confidence"] <= 1.0
    assert abs(sum(d1["probabilities"].values()) - 1.0) < 0.01
    assert d1["inference_ms"] >= 0.0

    # 180-degree phone flip around Z must yield identical probabilities
    acc_flip = [{"x": -p["x"], "y": -p["y"], "z": p["z"]} for p in acc]
    gyr_flip = [{"x": -p["x"], "y": -p["y"], "z": p["z"]} for p in gyr]
    r2 = client.post("/api/predict", json={"accel": acc_flip, "gyro": gyr_flip})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["predicted_activity"] == d1["predicted_activity"]
    assert d2["probabilities"] == d1["probabilities"]


def test_predict_rejects_short_buffer():
    acc, gyr = _synthetic_walking_series(50, seed=5)
    resp = client.post("/api/predict", json={"accel": acc, "gyro": gyr})
    assert resp.status_code == 422


def test_predict_csv_windows_and_majority_vote():
    acc, gyr = _synthetic_walking_series(250, seed=99)  # 250 samples -> 4 windows (0, 50, 100, 150)
    acc_csv = "seconds_elapsed,x,y,z\n" + "\n".join(
        f"{i / SAMPLING_HZ:.3f},{p['x']},{p['y']},{p['z']}" for i, p in enumerate(acc)
    )
    gyr_csv = "seconds_elapsed,x,y,z\n" + "\n".join(
        f"{i / SAMPLING_HZ:.3f},{p['x']},{p['y']},{p['z']}" for i, p in enumerate(gyr)
    )

    resp = client.post(
        "/api/predict-csv",
        files={
            "accel_file": ("Accelerometer.csv", acc_csv.encode("utf-8"), "text/csv"),
            "gyro_file": ("Gyroscope.csv", gyr_csv.encode("utf-8"), "text/csv"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_windows"] == 4
    assert len(data["windows"]) == 4
    assert data["majority_activity"] == "Walking"
    assert sum(data["activity_counts"].values()) == 4
    assert data["metadata"]["resampled_to_20hz"] is False


def test_predict_auto_mode_handles_handheld_tilt_and_g_units():
    rng = np.random.default_rng(42)
    t = np.arange(WINDOW_SIZE, dtype=np.float64) / SAMPLING_HZ
    u45 = np.array([0.0, 0.7071, 0.7071])
    e1 = np.array([1.0, 0.0, 0.0])

    # 1. Hand-held 45-deg walking (looking at screen) must predict Walking, NOT Sitting
    a_hw = (
        9.81 * u45
        + np.outer(2.2 * np.sin(2 * np.pi * 1.85 * t), u45)
        + np.outer(1.2 * np.cos(2 * np.pi * 1.85 * t), e1)
        + 0.35 * rng.normal(size=(WINDOW_SIZE, 3))
    )
    g_hw = np.column_stack([
        0.02 + 0.35 * np.sin(2 * np.pi * 1.85 * t),
        -0.02 + 0.25 * np.cos(2 * np.pi * 1.85 * t),
        0.01 + 0.30 * np.sin(2 * np.pi * 0.92 * t),
    ]) + 0.06 * rng.normal(size=(WINDOW_SIZE, 3))

    r_walk = client.post(
        "/api/predict",
        json={
            "accel": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in a_hw],
            "gyro": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in g_hw],
            "placement_mode": "auto",
        },
    )
    assert r_walk.status_code == 200
    assert r_walk.json()["predicted_activity"] == "Walking"

    # 2. Stationary 45-deg must STILL predict Sitting
    a_sit = 9.81 * u45 + 0.08 * rng.normal(size=(WINDOW_SIZE, 3))
    g_sit = 0.02 * rng.normal(size=(WINDOW_SIZE, 3))
    r_sit = client.post(
        "/api/predict",
        json={
            "accel": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in a_sit],
            "gyro": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in g_sit],
            "placement_mode": "auto",
        },
    )
    assert r_sit.status_code == 200
    assert r_sit.json()["predicted_activity"] == "Sitting"

    # 3. Jogging reported in g-units (~1.0 instead of ~9.81) with zero gyro must predict Jogging
    a_jog_g = (
        9.81 * u45
        + np.outer(8.5 * np.sin(2 * np.pi * 2.8 * t) + 2.5 * np.cos(2 * np.pi * 5.6 * t), u45)
        + np.outer(2.0 * np.cos(2 * np.pi * 2.8 * t), e1)
        + 0.7 * rng.normal(size=(WINDOW_SIZE, 3))
    ) / 9.80665
    g_zero = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(WINDOW_SIZE)]
    r_jog = client.post(
        "/api/predict",
        json={
            "accel": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in a_jog_g],
            "gyro": g_zero,
            "placement_mode": "auto",
        },
    )
    assert r_jog.status_code == 200
    assert r_jog.json()["predicted_activity"] == "Jogging"

