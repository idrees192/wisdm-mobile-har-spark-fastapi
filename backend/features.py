"""
Orientation-Invariant DSP Feature Extraction for Mobile HAR (WISDM 2019).

CS-404 Big Data Analytics — Group 16 (NUST Balochistan Campus)
Khizer (41), Muhammad Idrees (42, CMS 511495)

This module wraps the exact `compute_36_orientation_invariant_features()`
pipeline from `notebooks/Muhammad_Idrees_511495_Group16_BDA_Mobile_HAR_WISDM_v2.ipynb`
so live 5-second (100-sample @ 20 Hz) smartphone Accelerometer + Gyroscope
windows produce the exact 72 features in the exact column order expected by
`artifacts/phone_har_model.joblib`.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

WINDOW_SIZE: int = 100  # 5.0 seconds at 20 Hz
STEP_SIZE: int = 50  # 50% overlap (2.5s stride)
SAMPLING_HZ: float = 20.0

FEATURE_NAMES: list[str] = [
    # Orientation-flip-safe axis means & sorted gravity / tilt (7)
    "abs_x_mean", "abs_y_mean", "abs_z_mean",
    "grav_abs_max", "grav_abs_mid", "grav_abs_min", "tilt_angle_deg",
    # Rotation-invariant sorted axis spreads (3)
    "std_max", "std_mid", "std_min",
    # Raw 3D magnitude & energy (6)
    "mag_mean", "mag_std", "mag_min", "mag_max", "mag_iqr", "sma",
    # Butterworth high-pass body magnitude (4)
    "body_mag_mean", "body_mag_std", "body_mag_max", "body_mag_iqr",
    # Gravity-projected vertical vs horizontal body motion (7)
    "vert_mean", "vert_std", "vert_iqr", "vert_max",
    "horiz_mean", "horiz_std", "vert_horiz_ratio",
    # 3D Jerk magnitude & zero-crossing rate (4)
    "jerk_mean", "jerk_std", "jerk_max", "zcr",
    # Multi-band FFT spectrum on body magnitude (5)
    "fft_low_e", "fft_mid_e", "fft_high_e", "fft_dom_freq", "fft_entropy",
]

ACCEL_36_COLS: list[str] = [f"acc_{c}" for c in FEATURE_NAMES]
GYRO_36_COLS: list[str] = [f"gyro_{c}" for c in FEATURE_NAMES]
FUSED_72_COLS: list[str] = ACCEL_36_COLS + GYRO_36_COLS

DEFAULT_FREQS: np.ndarray = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / SAMPLING_HZ)


def _butter_lowpass_gravity(
    arr: np.ndarray, cutoff_hz: float = 0.5, fs: float = SAMPLING_HZ
) -> np.ndarray:
    """3rd-order zero-phase Butterworth low-pass filter (0.5 Hz) for gravity."""
    nyq = 0.5 * fs
    b, a = butter(3, cutoff_hz / nyq, btype="low", analog=False)
    if len(arr) <= 15:
        return np.full_like(arr, float(np.mean(arr)), dtype=np.float64)
    return filtfilt(b, a, arr)


def compute_36_orientation_invariant_features(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    freqs: np.ndarray | None = None,
) -> tuple[float, ...]:
    """
    Exact 36 orientation-invariant DSP & FFT features from the v2 Spark notebook.

    Parameters
    ----------
    x, y, z : np.ndarray
        1D sensor axis arrays (typically 100 samples = 5.0s at 20 Hz).
    freqs : np.ndarray | None
        Frequency bins from `np.fft.rfftfreq(len(x), d=1.0 / SAMPLING_HZ)`.
        Computed automatically if omitted.

    Returns
    -------
    tuple[float, ...]
        36 finite float features matching `FEATURE_NAMES`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)

    if freqs is None:
        freqs = (
            DEFAULT_FREQS
            if len(x) == WINDOW_SIZE
            else np.fft.rfftfreq(len(x), d=1.0 / SAMPLING_HZ)
        )

    # 1. Separate Gravity (low-pass 0.5 Hz) vs Body motion (high-pass)
    gx = _butter_lowpass_gravity(x, 0.5, SAMPLING_HZ)
    gy = _butter_lowpass_gravity(y, 0.5, SAMPLING_HZ)
    gz = _butter_lowpass_gravity(z, 0.5, SAMPLING_HZ)

    bx = x - gx
    by = y - gy
    bz = z - gz

    # 2. Orientation-flip-safe axis means & sorted gravity components
    abs_x_mean = float(np.abs(np.mean(x)))
    abs_y_mean = float(np.abs(np.mean(y)))
    abs_z_mean = float(np.abs(np.mean(z)))

    g_vec = np.array(
        [float(np.mean(gx)), float(np.mean(gy)), float(np.mean(gz))],
        dtype=np.float64,
    )
    g_abs_sorted = np.sort(np.abs(g_vec))[::-1]
    grav_abs_max = float(g_abs_sorted[0])
    grav_abs_mid = float(g_abs_sorted[1])
    grav_abs_min = float(g_abs_sorted[2])

    g_norm = float(np.linalg.norm(g_vec))
    if g_norm > 1e-6:
        cos_tilt = float(np.clip(grav_abs_max / g_norm, 0.0, 1.0))
        tilt_angle_deg = float(np.degrees(np.arccos(cos_tilt)))
        g_unit = g_vec / g_norm
    else:
        tilt_angle_deg = 0.0
        g_unit = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # 3. Rotation-invariant sorted axis spreads
    stds_sorted = np.sort(
        np.array([np.std(x), np.std(y), np.std(z)], dtype=np.float64)
    )[::-1]
    std_max, std_mid, std_min = (
        float(stds_sorted[0]),
        float(stds_sorted[1]),
        float(stds_sorted[2]),
    )

    # 4. Raw 3D magnitude & SMA
    mag = np.sqrt(x * x + y * y + z * z)
    mag_q75, mag_q25 = np.percentile(mag, [75, 25])
    sma = float(np.mean(np.abs(x) + np.abs(y) + np.abs(z)))

    # 5. Body magnitude
    body_mag = np.sqrt(bx * bx + by * by + bz * bz)
    bmag_q75, bmag_q25 = np.percentile(body_mag, [75, 25])

    # 6. Gravity-projected Vertical vs Horizontal body acceleration (100% orientation-invariant)
    b_mat = np.column_stack([bx, by, bz])
    b_vert = b_mat @ g_unit
    b_vert_abs = np.abs(b_vert)
    b_horiz_vec = b_mat - np.outer(b_vert, g_unit)
    b_horiz = np.linalg.norm(b_horiz_vec, axis=1)

    vq75, vq25 = np.percentile(b_vert_abs, [75, 25])
    vert_mean = float(np.mean(b_vert_abs))
    vert_std = float(np.std(b_vert))
    vert_iqr = float(vq75 - vq25)
    vert_max = float(np.max(b_vert_abs))
    horiz_mean = float(np.mean(b_horiz))
    horiz_std = float(np.std(b_horiz))
    vert_horiz_ratio = float(vert_std / (horiz_std + 1e-6))

    # 7. 3D Jerk magnitude (rate of change of body acceleration)
    dt = 1.0 / SAMPLING_HZ
    jx = np.diff(bx) / dt
    jy = np.diff(by) / dt
    jz = np.diff(bz) / dt
    jerk_mag = np.sqrt(jx * jx + jy * jy + jz * jz)
    jerk_mean = float(np.mean(jerk_mag))
    jerk_std = float(np.std(jerk_mag))
    jerk_max = float(np.max(jerk_mag))

    # Zero-crossing rate on mean-centered body magnitude
    bmag_centered = body_mag - np.mean(body_mag)
    zcr = float(np.mean(np.diff(np.signbit(bmag_centered)).astype(np.float64)))

    # 8. Multi-band FFT on mean-centered body magnitude
    fft_mag = np.abs(np.fft.rfft(bmag_centered))
    power = fft_mag ** 2
    total_power = float(np.sum(power))
    n_pts = float(len(x))

    low_mask = (freqs >= 0.5) & (freqs < 1.5)
    mid_mask = (freqs >= 1.5) & (freqs < 3.0)
    high_mask = freqs >= 3.0

    fft_low_e = float(np.sum(power[low_mask]) / n_pts)
    fft_mid_e = float(np.sum(power[mid_mask]) / n_pts)
    fft_high_e = float(np.sum(power[high_mask]) / n_pts)

    if len(fft_mag) > 1 and total_power > 1e-12:
        dom_idx = int(np.argmax(fft_mag[1:]) + 1)
        fft_dom_freq = float(freqs[dom_idx])
        psd_norm = power / total_power
        psd_pos = psd_norm[psd_norm > 1e-12]
        fft_entropy = float(-np.sum(psd_pos * np.log2(psd_pos)))
    else:
        fft_dom_freq = 0.0
        fft_entropy = 0.0

    return (
        abs_x_mean, abs_y_mean, abs_z_mean,
        grav_abs_max, grav_abs_mid, grav_abs_min, tilt_angle_deg,
        std_max, std_mid, std_min,
        float(np.mean(mag)), float(np.std(mag)), float(np.min(mag)), float(np.max(mag)), float(mag_q75 - mag_q25), sma,
        float(np.mean(body_mag)), float(np.std(body_mag)), float(np.max(body_mag)), float(bmag_q75 - bmag_q25),
        vert_mean, vert_std, vert_iqr, vert_max,
        horiz_mean, horiz_std, vert_horiz_ratio,
        jerk_mean, jerk_std, jerk_max, zcr,
        fft_low_e, fft_mid_e, fft_high_e, fft_dom_freq, fft_entropy,
    )


def samples_to_xyz(
    samples: Sequence[Mapping[str, float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a list of `{x, y, z}` dicts or `(N, 3)` array into float64 `(x, y, z)` arrays."""
    if isinstance(samples, np.ndarray):
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected array of shape (N, 3); got {arr.shape}.")
        x, y, z = arr[:, 0], arr[:, 1], arr[:, 2]
    else:
        n = len(samples)
        if n == 0:
            raise ValueError("Sensor sample buffer is empty.")
        x = np.empty(n, dtype=np.float64)
        y = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        for i, pt in enumerate(samples):
            x[i] = float(pt["x"])
            y[i] = float(pt["y"])
            z[i] = float(pt["z"])

    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))):
        raise ValueError("Sensor buffer contains NaN or infinite values.")
    return x, y, z


def extract_fused_72_features(
    accel: Sequence[Mapping[str, float]] | np.ndarray,
    gyro: Sequence[Mapping[str, float]] | np.ndarray,
    feature_order: Sequence[str] | None = None,
    window_size: int = WINDOW_SIZE,
) -> pd.DataFrame:
    """
    Extract a single 1-row DataFrame of 72 fused Accel+Gyro features from the
    latest `window_size` (default 100 = 5.0s @ 20 Hz) samples.

    Aligns columns strictly to `feature_order` (defaults to `FUSED_72_COLS`,
    matching `bundle["features"]`).
    """
    ax, ay, az = samples_to_xyz(accel)
    gx, gy, gz = samples_to_xyz(gyro)

    if len(ax) < window_size or len(gx) < window_size:
        raise ValueError(
            f"Need at least {window_size} samples for both accel ({len(ax)}) "
            f"and gyro ({len(gx)})."
        )

    # Use the most recent 5-second window if caller sends a longer rolling buffer
    ax, ay, az = ax[-window_size:], ay[-window_size:], az[-window_size:]
    gx, gy, gz = gx[-window_size:], gy[-window_size:], gz[-window_size:]

    freqs = (
        DEFAULT_FREQS
        if window_size == WINDOW_SIZE
        else np.fft.rfftfreq(window_size, d=1.0 / SAMPLING_HZ)
    )

    acc_36 = compute_36_orientation_invariant_features(ax, ay, az, freqs)
    gyr_36 = compute_36_orientation_invariant_features(gx, gy, gz, freqs)

    row_map = dict(zip(FUSED_72_COLS, acc_36 + gyr_36))
    cols = list(feature_order) if feature_order is not None else FUSED_72_COLS

    df = pd.DataFrame([[row_map[c] for c in cols]], columns=cols, dtype=np.float64)
    return df


def extract_sliding_window_features(
    accel_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
    gyro_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
    feature_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """
    Slice synchronized Accel + Gyro streams into overlapping 5-second windows
    (default 100 samples, 50% overlap / 50-sample stride) and compute the
    exact 72-feature matrix matching `bundle["features"]`.
    """
    ax, ay, az = (np.asarray(a, dtype=np.float64) for a in accel_xyz)
    gx, gy, gz = (np.asarray(g, dtype=np.float64) for g in gyro_xyz)

    if not (len(ax) == len(ay) == len(az)):
        raise ValueError(f"Accelerometer axes must have equal length; got {(len(ax), len(ay), len(az))}.")
    if not (len(gx) == len(gy) == len(gz)):
        raise ValueError(f"Gyroscope axes must have equal length; got {(len(gx), len(gy), len(gz))}.")
    if not (
        np.all(np.isfinite(ax)) and np.all(np.isfinite(ay)) and np.all(np.isfinite(az))
        and np.all(np.isfinite(gx)) and np.all(np.isfinite(gy)) and np.all(np.isfinite(gz))
    ):
        raise ValueError("Sensor streams contain NaN or infinite values.")

    n_samples = min(len(ax), len(gx))
    if n_samples < window_size:
        raise ValueError(
            f"Need at least {window_size} synchronized samples (5s at 20 Hz); got {n_samples}."
        )

    freqs = (
        DEFAULT_FREQS
        if window_size == WINDOW_SIZE
        else np.fft.rfftfreq(window_size, d=1.0 / SAMPLING_HZ)
    )
    cols = list(feature_order) if feature_order is not None else FUSED_72_COLS
    idx_map = [FUSED_72_COLS.index(c) for c in cols]

    rows: list[list[float]] = []
    for start in range(0, n_samples - window_size + 1, step_size):
        end = start + window_size
        acc_f = compute_36_orientation_invariant_features(
            ax[start:end], ay[start:end], az[start:end], freqs
        )
        gyr_f = compute_36_orientation_invariant_features(
            gx[start:end], gy[start:end], gz[start:end], freqs
        )
        combined = acc_f + gyr_f
        rows.append([combined[i] for i in idx_map])

    return pd.DataFrame(rows, columns=cols, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pytest unit tests (runnable directly via `pytest backend/features.py`)
# ---------------------------------------------------------------------------

def _make_synthetic_window(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic 5s @ 20 Hz walking-like 3-axis accel + gyro arrays."""
    rng = np.random.default_rng(seed)
    t = np.arange(WINDOW_SIZE, dtype=np.float64) / SAMPLING_HZ
    # Gravity tilted across axes + periodic step harmonics + noise
    acc = np.column_stack([
        1.8 + 1.4 * np.sin(2 * np.pi * 1.9 * t) + 0.3 * rng.normal(size=WINDOW_SIZE),
        -9.3 + 2.6 * np.sin(2 * np.pi * 1.9 * t + 0.5) + 0.4 * rng.normal(size=WINDOW_SIZE),
        2.1 + 1.1 * np.cos(2 * np.pi * 3.8 * t) + 0.25 * rng.normal(size=WINDOW_SIZE),
    ])
    gyr = np.column_stack([
        0.05 + 0.9 * np.sin(2 * np.pi * 1.9 * t + 0.2) + 0.1 * rng.normal(size=WINDOW_SIZE),
        -0.08 + 0.6 * np.cos(2 * np.pi * 1.9 * t) + 0.1 * rng.normal(size=WINDOW_SIZE),
        0.04 + 0.7 * np.sin(2 * np.pi * 0.95 * t) + 0.08 * rng.normal(size=WINDOW_SIZE),
    ])
    return acc, gyr


def test_180_degree_phone_flip_invariance():
    """
    Verify 180-degree phone flip invariance across all three physical 180°
    rotations (Rx(180°), Ry(180°), Rz(180°)) plus full sign inversion:
    max absolute difference across all 72 features must be < 1e-9.
    """
    acc, gyr = _make_synthetic_window(seed=2026)
    base = extract_fused_72_features(acc, gyr).to_numpy(dtype=np.float64)

    flip_signs = [
        np.array([-1.0, -1.0, 1.0]),   # 180° rotation around Z (upside-down in pocket)
        np.array([-1.0, 1.0, -1.0]),   # 180° rotation around Y (screen facing in vs out)
        np.array([1.0, -1.0, -1.0]),   # 180° rotation around X (top-bottom flip)
        np.array([-1.0, -1.0, -1.0]),  # Full axis negation
    ]

    for signs in flip_signs:
        flipped = extract_fused_72_features(acc * signs, gyr * signs).to_numpy(dtype=np.float64)
        max_diff = float(np.max(np.abs(base - flipped)))
        assert max_diff < 1e-9, f"Flip {signs.tolist()} exceeded tolerance: max_diff={max_diff:.3e}"


def test_zero_nans_and_finite_outputs():
    """Verify zero NaNs/Infs for normal, stationary, constant, and all-zero windows."""
    acc, gyr = _make_synthetic_window(seed=7)
    cases: Iterable[tuple[str, np.ndarray, np.ndarray]] = [
        ("walking_synthetic", acc, gyr),
        ("all_zeros", np.zeros((WINDOW_SIZE, 3)), np.zeros((WINDOW_SIZE, 3))),
        (
            "pure_gravity_stationary",
            np.tile([0.0, 9.81, 0.0], (WINDOW_SIZE, 1)),
            np.zeros((WINDOW_SIZE, 3)),
        ),
        (
            "tiny_noise",
            np.full((WINDOW_SIZE, 3), 1e-9),
            np.full((WINDOW_SIZE, 3), -1e-9),
        ),
    ]

    for name, a_arr, g_arr in cases:
        df = extract_fused_72_features(a_arr, g_arr)
        assert df.shape == (1, 72), f"{name}: unexpected shape {df.shape}"
        vals = df.to_numpy(dtype=np.float64)
        assert not np.isnan(vals).any(), f"{name}: NaN detected in features"
        assert np.isfinite(vals).all(), f"{name}: non-finite value detected in features"


def test_feature_order_matches_saved_joblib_bundle():
    """Verify `FUSED_72_COLS` matches `artifacts/phone_har_model.joblib` exact column order."""
    from pathlib import Path
    import joblib

    model_path = Path(__file__).resolve().parent.parent / "artifacts" / "phone_har_model.joblib"
    assert model_path.exists(), f"Missing trained bundle at {model_path}"
    bundle = joblib.load(model_path)
    assert bundle["features"] == FUSED_72_COLS
    assert len(bundle["features"]) == 72

    acc, gyr = _make_synthetic_window(seed=16)
    df = extract_fused_72_features(acc, gyr, feature_order=bundle["features"])
    assert list(df.columns) == bundle["features"]
    probs = bundle["model"].predict_proba(df)[0]
    assert np.isclose(float(np.sum(probs)), 1.0, atol=1e-6)
