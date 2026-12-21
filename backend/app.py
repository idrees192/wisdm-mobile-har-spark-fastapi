"""
FastAPI Backend for Mobile Human Activity Recognition (WISDM 2019 & Apache Spark).

CS-404 Big Data Analytics — Group 16 (NUST Balochistan Campus)
Khizer (41), Muhammad Idrees (42, CMS 511495)

Endpoints:
  GET  /                 -> Serves single-page web UI (frontend/index.html)
  GET  /api/health       -> Service & model status
  GET  /api/metrics      -> Verified PySpark benchmarks & evaluation JSON
  POST /api/predict      -> Real-time 5s window (20 Hz) JSON inference
  POST /api/predict-csv  -> Dual CSV (Accelerometer + Gyroscope) batch inference
"""

from __future__ import annotations

import io
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from backend.features import (
    FUSED_72_COLS,
    SAMPLING_HZ,
    STEP_SIZE,
    WINDOW_SIZE,
    _butter_lowpass_gravity,
    extract_fused_72_features,
    extract_sliding_window_features,
)

logger = logging.getLogger("uvicorn.error")

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FRONTEND_FILE = ROOT_DIR / "frontend" / "index.html"
MODEL_PATH = ARTIFACTS_DIR / "phone_har_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics_summary.json"


# ---------------------------------------------------------------------------
# Artifact Loading
# ---------------------------------------------------------------------------

def _load_model_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("Invalid phone_har_model.joblib format: expected keys 'model', 'features', 'classes'.")
    if bundle["features"] != FUSED_72_COLS:
        raise ValueError("Model feature list does not match FUSED_72_COLS.")
    return bundle


MODEL_BUNDLE = _load_model_bundle()
HAR_MODEL = MODEL_BUNDLE["model"]
FEATURE_ORDER: list[str] = list(MODEL_BUNDLE["features"])
MODEL_CLASSES: list[str] = list(MODEL_BUNDLE.get("classes", HAR_MODEL.classes_))


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class SensorPoint(BaseModel):
    x: float
    y: float
    z: float

    @field_validator("x", "y", "z")
    @classmethod
    def _must_be_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Sensor axis values must be finite numbers.")
        return v


class PredictRequest(BaseModel):
    accel: list[SensorPoint] = Field(
        ..., min_length=WINDOW_SIZE, description="Accelerometer samples in m/s² (>= 100 samples at 20 Hz)"
    )
    gyro: list[SensorPoint] = Field(
        ..., min_length=WINDOW_SIZE, description="Gyroscope samples in rad/s (>= 100 samples at 20 Hz)"
    )
    placement_mode: Literal["pocket", "auto", "handheld"] = Field(
        default="pocket",
        description=(
            "Sensor coordinate handling: 'pocket' runs raw WISDM coordinates verbatim; "
            "'auto' auto-scales g-units/missing-gravity and aligns tilted hand-held motion to upright WISDM frame; "
            "'handheld' always aligns dynamic motion to upright WISDM frame regardless of screen tilt."
        ),
    )


class PredictResponse(BaseModel):
    predicted_activity: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Mobile HAR — WISDM 2019 & Apache Spark (Group 16)",
    description="Real-time orientation-invariant smartphone Human Activity Recognition API.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    if not FRONTEND_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_FILE, media_type="text/html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": HAR_MODEL is not None,
        "num_features": len(FEATURE_ORDER),
        "classes": MODEL_CLASSES,
        "window_size": WINDOW_SIZE,
        "step_size": STEP_SIZE,
        "sampling_hz": SAMPLING_HZ,
        "metrics_available": METRICS_PATH.exists(),
    }


@app.get("/api/metrics")
async def get_metrics() -> JSONResponse:
    """Return verified PySpark Lakehouse benchmarks and evaluation metrics directly from disk."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="artifacts/metrics_summary.json not found.")
    try:
        payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read metrics_summary.json: {exc}") from exc
    return JSONResponse(content=payload)


def _align_gravity_to_upright(
    acc: np.ndarray, gyr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rigid 3D Rodrigues rotation mapping the window's mean gravity vector onto
    the canonical WISDM upright pocket axis [0, -1, 0]. Preserves all 3D
    norms, vertical/horizontal projections, jerk, and FFT spectra exactly.
    """
    g = np.mean(acc, axis=0)
    gn = float(np.linalg.norm(g))
    if gn < 1e-6:
        return acc, gyr
    u = g / gn
    v = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    c = float(np.dot(u, v))
    if c > 0.999999:
        rot = np.eye(3, dtype=np.float64)
    elif c < -0.999999:
        rot = np.diag([1.0, -1.0, -1.0])
    else:
        axis = np.cross(u, v)
        s = float(np.linalg.norm(axis))
        k = np.array(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ],
            dtype=np.float64,
        )
        rot = np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - c) / (s * s))
    return acc @ rot.T, gyr @ rot.T


def _predict_with_placement_adaptation(
    acc_arr: np.ndarray, gyr_arr: np.ndarray, placement_mode: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Run 72-feature DSP extraction and model inference with optional real-phone
    domain adaptation ('auto' / 'handheld') while keeping 'pocket' 100% verbatim.
    """
    acc = acc_arr.copy()
    gyr = gyr_arr.copy()
    meta: dict[str, Any] = {
        "mode": placement_mode,
        "scaled_g": False,
        "injected_grav": False,
        "aligned": False,
    }

    g_vec = np.mean(acc, axis=0)
    g_norm = float(np.linalg.norm(g_vec))

    if placement_mode != "pocket":
        # 1. Auto-detect g-unit sensors (~1.0 instead of ~9.81 m/s²)
        if 0.45 < g_norm < 2.2:
            acc = acc * 9.80665
            g_vec = np.mean(acc, axis=0)
            g_norm = float(np.linalg.norm(g_vec))
            meta["scaled_g"] = True

        # 2. Measure high-pass (>0.5 Hz) body motion intensity
        gx = _butter_lowpass_gravity(acc[:, 0])
        gy = _butter_lowpass_gravity(acc[:, 1])
        gz = _butter_lowpass_gravity(acc[:, 2])
        body_mag_mean = float(
            np.mean(np.sqrt((acc[:, 0] - gx) ** 2 + (acc[:, 1] - gy) ** 2 + (acc[:, 2] - gz) ** 2))
        )

        # 3. Missing gravity (linear acceleration only): restore upright gravity baseline
        if g_norm < 2.5 and body_mag_mean >= 0.45:
            acc = acc + np.array([0.0, -9.80665, 0.0], dtype=np.float64)
            g_vec = np.mean(acc, axis=0)
            g_norm = float(np.linalg.norm(g_vec))
            meta["injected_grav"] = True

        upright_ratio = abs(float(g_vec[1])) / (g_norm + 1e-6)
        meta["body_mag_mean"] = round(body_mag_mean, 2)
        meta["g_norm"] = round(g_norm, 2)
        meta["gyro_mag_mean"] = round(float(np.mean(np.linalg.norm(gyr, axis=1))), 2)

        # 4. Align tilted hand-held phone frame to WISDM upright axis ONLY during motion
        #    (stationary windows keep raw gravity tilt so Sitting vs Standing works accurately)
        if placement_mode == "handheld" and body_mag_mean >= 0.65:
            acc, gyr = _align_gravity_to_upright(acc, gyr)
            meta["aligned"] = True
        elif placement_mode == "auto" and body_mag_mean >= 0.65 and upright_ratio < 0.80:
            acc, gyr = _align_gravity_to_upright(acc, gyr)
            meta["aligned"] = True

        feat_df = extract_fused_72_features(
            acc, gyr, feature_order=FEATURE_ORDER, window_size=WINDOW_SIZE
        )
        probs_raw = HAR_MODEL.predict_proba(feat_df)[0]

        # Safety pass in 'auto' mode: if clearly moving (>=0.85 m/s²) at moderate tilt (~30-37°)
        # and unaligned orientation still collapsed to Sitting, re-evaluate aligned to upright frame
        if (
            placement_mode == "auto"
            and not meta["aligned"]
            and body_mag_mean >= 0.85
            and str(HAR_MODEL.classes_[int(np.argmax(probs_raw))]) == "Sitting"
        ):
            acc_al, gyr_al = _align_gravity_to_upright(acc, gyr)
            feat_al = extract_fused_72_features(
                acc_al, gyr_al, feature_order=FEATURE_ORDER, window_size=WINDOW_SIZE
            )
            probs_raw = HAR_MODEL.predict_proba(feat_al)[0]
            meta["aligned"] = True

        return probs_raw, meta

    feat_df = extract_fused_72_features(
        acc, gyr, feature_order=FEATURE_ORDER, window_size=WINDOW_SIZE
    )
    probs_raw = HAR_MODEL.predict_proba(feat_df)[0]
    return probs_raw, meta


@app.post("/api/predict", response_model=PredictResponse)
async def predict_window(req: PredictRequest) -> PredictResponse:
    """
    Extract 72 orientation-invariant DSP + FFT features from the latest 5-second
    (100-sample @ 20 Hz) accelerometer + gyroscope window and classify activity.
    """
    t0 = time.perf_counter()
    try:
        acc_arr = np.array([[p.x, p.y, p.z] for p in req.accel[-WINDOW_SIZE:]], dtype=np.float64)
        gyr_arr = np.array([[p.x, p.y, p.z] for p in req.gyro[-WINDOW_SIZE:]], dtype=np.float64)
        probs_raw, diag = _predict_with_placement_adaptation(
            acc_arr, gyr_arr, req.placement_mode
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    classes = list(HAR_MODEL.classes_)
    best_idx = int(np.argmax(probs_raw))
    predicted_activity = str(classes[best_idx])
    confidence = round(float(probs_raw[best_idx]), 4)
    probabilities = {
        str(cls): round(float(prob), 4)
        for cls, prob in sorted(zip(classes, probs_raw), key=lambda kv: kv[1], reverse=True)
    }

    if req.placement_mode != "pocket":
        logger.info(
            "[predict] mode=%s g=%.2f body=%.2f gyro=%.2f aligned=%s -> %s (%.1f%%)",
            diag.get("mode"),
            diag.get("g_norm", 0.0),
            diag.get("body_mag_mean", 0.0),
            diag.get("gyro_mag_mean", 0.0),
            diag.get("aligned"),
            predicted_activity,
            confidence * 100.0,
        )

    return PredictResponse(
        predicted_activity=predicted_activity,
        confidence=confidence,
        probabilities=probabilities,
        inference_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# CSV Parsing & Resampling Helpers for /api/predict-csv
# ---------------------------------------------------------------------------

def _resolve_xyz_columns(df: pd.DataFrame, sensor_label: str) -> tuple[str, str, str]:
    """
    Locate X, Y, Z columns across common smartphone logger CSV schemas:
      - Standard / Notebook / Sensor Logger: x, y, z
      - Physics Toolbox: ax/ay/az, gx/gy/gz, wx/wy/wz
      - Phyphox: 'acceleration x (m/s^2)', 'gyroscope x (rad/s)', etc.
    """
    lower_map = {c.strip().lower(): c for c in df.columns}

    candidate_triples = [
        ("x", "y", "z"),
        ("ax", "ay", "az"),
        ("gx", "gy", "gz"),
        ("wx", "wy", "wz"),
        ("acc_x", "acc_y", "acc_z"),
        ("gyro_x", "gyro_y", "gyro_z"),
    ]
    for cx, cy, cz in candidate_triples:
        if cx in lower_map and cy in lower_map and cz in lower_map:
            return lower_map[cx], lower_map[cy], lower_map[cz]

    # Fallback substring matching for Phyphox-style headers like "Acceleration x (m/s^2)"
    def _find_axis(axis: str) -> str | None:
        patterns = [
            f" {axis} ",
            f" {axis}(",
            f"_{axis}",
            f"-{axis}",
            f"{axis} (",
        ]
        for lc, orig in lower_map.items():
            if lc == axis or lc.endswith(f" {axis}") or any(p in lc for p in patterns):
                if "time" not in lc and "elapsed" not in lc:
                    return orig
        return None

    fx, fy, fz = _find_axis("x"), _find_axis("y"), _find_axis("z")
    if fx and fy and fz:
        return fx, fy, fz

    raise ValueError(
        f"{sensor_label} CSV must contain x, y, z columns (found: {list(df.columns)})."
    )


def _extract_time_seconds(df: pd.DataFrame) -> np.ndarray | None:
    """Detect a monotonic time column (seconds_elapsed, time (s), timestamp) and return seconds from 0."""
    lower_map = {c.strip().lower(): c for c in df.columns}
    for key in ("seconds_elapsed", "time (s)", "time_s", "elapsed_s", "time", "timestamp"):
        for lc, orig in lower_map.items():
            if lc == key or (key == "time (s)" and lc.startswith("time") and "(s)" in lc):
                vals = pd.to_numeric(df[orig], errors="coerce").to_numpy(dtype=np.float64)
                if np.all(np.isfinite(vals)) and len(vals) >= 10:
                    span = float(vals[-1] - vals[0])
                    if span <= 0:
                        continue
                    # Auto-detect nanosecond / millisecond epoch timestamps
                    dt_med = float(np.median(np.diff(vals)))
                    if dt_med <= 0:
                        continue
                    if dt_med > 1e5:  # nanoseconds
                        vals = (vals - vals[0]) / 1e9
                    elif dt_med > 2.0:  # milliseconds (e.g. 50 ms at 20 Hz)
                        vals = (vals - vals[0]) / 1e3
                    else:
                        vals = vals - vals[0]
                    return vals
    return None


def _parse_sensor_csv(
    raw_bytes: bytes, sensor_label: str, auto_resample: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, bool, int]:
    """Parse an uploaded CSV file into clean float64 (x, y, z) arrays at ~20 Hz."""
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse {sensor_label} CSV: {exc}") from exc

    if df.empty:
        raise ValueError(f"{sensor_label} CSV is empty.")

    cx, cy, cz = _resolve_xyz_columns(df, sensor_label)
    raw_rows = len(df)

    # Coerce numeric and drop rows with missing axis values
    sub = df[[cx, cy, cz]].apply(pd.to_numeric, errors="coerce")
    valid_mask = sub.notna().all(axis=1)
    sub = sub.loc[valid_mask]
    df_valid = df.loc[valid_mask]

    x = sub[cx].to_numpy(dtype=np.float64)
    y = sub[cy].to_numpy(dtype=np.float64)
    z = sub[cz].to_numpy(dtype=np.float64)

    t_sec = _extract_time_seconds(df_valid)
    detected_hz: float | None = None
    resampled = False

    if t_sec is not None and len(t_sec) >= 10:
        diffs = np.diff(t_sec)
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            detected_hz = round(float(1.0 / np.median(pos_diffs)), 2)
            # Only resample if clearly recorded at a much higher rate (e.g. 50-200 Hz phone logger)
            if auto_resample and detected_hz > 28.0:
                duration = float(t_sec[-1] - t_sec[0])
                n_target = int(math.floor(duration * SAMPLING_HZ)) + 1
                if n_target >= WINDOW_SIZE:
                    t_grid = np.arange(n_target, dtype=np.float64) / SAMPLING_HZ
                    x = np.interp(t_grid, t_sec, x)
                    y = np.interp(t_grid, t_sec, y)
                    z = np.interp(t_grid, t_sec, z)
                    resampled = True

    return x, y, z, detected_hz, resampled, raw_rows


@app.post("/api/predict-csv")
async def predict_csv(
    accel_file: UploadFile = File(..., description="Accelerometer.csv file"),
    gyro_file: UploadFile = File(..., description="Gyroscope.csv file"),
    resample: bool = Query(
        default=True,
        description="Auto-resample high-frequency (>28 Hz) phone logs down to 20 Hz when timestamps exist.",
    ),
) -> dict[str, Any]:
    """
    Accept uploaded Accelerometer.csv and Gyroscope.csv files, slice into
    overlapping 5-second windows (100 samples, 50% overlap at 20 Hz), and return
    window-by-window predictions plus overall majority vote.
    """
    t0 = time.perf_counter()
    accel_bytes = await accel_file.read()
    gyro_bytes = await gyro_file.read()

    try:
        ax, ay, az, acc_hz, acc_resamp, acc_raw_rows = _parse_sensor_csv(
            accel_bytes, "Accelerometer", auto_resample=resample
        )
        gx, gy, gz, gyr_hz, gyr_resamp, gyr_raw_rows = _parse_sensor_csv(
            gyro_bytes, "Gyroscope", auto_resample=resample
        )

        feat_df = extract_sliding_window_features(
            (ax, ay, az),
            (gx, gy, gz),
            window_size=WINDOW_SIZE,
            step_size=STEP_SIZE,
            feature_order=FEATURE_ORDER,
        )
        probs_matrix = HAR_MODEL.predict_proba(feat_df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV prediction failed: {exc}") from exc

    classes = list(HAR_MODEL.classes_)
    windows: list[dict[str, Any]] = []
    pred_labels: list[str] = []
    class_prob_sums: dict[str, float] = {str(c): 0.0 for c in classes}

    for w_idx, probs_row in enumerate(probs_matrix):
        best_idx = int(np.argmax(probs_row))
        label = str(classes[best_idx])
        conf = round(float(probs_row[best_idx]), 4)
        pred_labels.append(label)

        prob_dict: dict[str, float] = {}
        for cls, prob in sorted(zip(classes, probs_row), key=lambda kv: kv[1], reverse=True):
            cls_str = str(cls)
            prob_f = float(prob)
            prob_dict[cls_str] = round(prob_f, 4)
            class_prob_sums[cls_str] += prob_f

        start_sec = round((w_idx * STEP_SIZE) / SAMPLING_HZ, 2)
        end_sec = round(((w_idx * STEP_SIZE) + WINDOW_SIZE) / SAMPLING_HZ, 2)
        windows.append({
            "window_idx": w_idx,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "predicted_activity": label,
            "confidence": conf,
            "probabilities": prob_dict,
        })

    counts = Counter(pred_labels)
    # Majority vote; tie-break by highest cumulative predicted probability
    majority_activity = max(
        counts.keys(),
        key=lambda act: (counts[act], class_prob_sums.get(act, 0.0)),
    )
    majority_confs = [w["confidence"] for w in windows if w["predicted_activity"] == majority_activity]
    majority_confidence = round(float(np.mean(majority_confs)), 4) if majority_confs else 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    used_samples = min(len(ax), len(gx))

    return {
        "majority_activity": majority_activity,
        "majority_confidence": majority_confidence,
        "total_windows": len(windows),
        "activity_counts": dict(counts.most_common()),
        "windows": windows,
        "inference_ms": elapsed_ms,
        "metadata": {
            "accel_filename": accel_file.filename,
            "gyro_filename": gyro_file.filename,
            "accel_rows": acc_raw_rows,
            "gyro_rows": gyr_raw_rows,
            "used_samples": used_samples,
            "detected_hz": acc_hz or gyr_hz,
            "resampled_to_20hz": bool(acc_resamp or gyr_resamp),
        },
    }
