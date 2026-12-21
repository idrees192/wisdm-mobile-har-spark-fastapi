# Verification Report — Mobile HAR (WISDM 2019 & Apache Spark)

**Project:** CS-404 Big Data Analytics (Fall 2026), NUST Balochistan Campus — Group 16 (Khizer, Muhammad Idrees — CMS 511495)  
**Overall Verdict:** **PASS — All 3 Independent Reviewer Roles & Post-Fix Re-Tests Green**

---

## 1. Stage 1 — Build Artifacts Verified

| Component | Path | Status |
|---|---|---|
| Reference v2 Notebook | `notebooks/Muhammad_Idrees_511495_Group16_BDA_Mobile_HAR_WISDM_v2.ipynb` | Present |
| Trained Model Bundle | `artifacts/phone_har_model.joblib` (5-class `LogisticRegression`, 72 features, `sklearn 1.6.1`) | Present |
| Verified Spark Metrics | `artifacts/metrics_summary.json` | Present |
| DSP Feature Pipeline | `backend/features.py` | Built & Verified |
| FastAPI Application | `backend/app.py` | Built & Verified |
| 4-Tab Responsive Web UI | `frontend/index.html` | Built & Verified |
| Container & Dependencies | `Dockerfile`, `.dockerignore`, `requirements.txt`, `pytest.ini`, `README.md` | Built & Verified |
| API Integration Tests | `tests/test_api.py` | Built & Verified |

---

## 2. Stage 2 — Independent Multi-Role Verification Results

### Role 1: Math & Parity Reviewer — **PASS**
- **Verbatim & Numerical Parity (Notebook Cell 10 vs `backend/features.py`):** Line-by-line identical Butterworth 3rd-order `0.5 Hz` `filtfilt` gravity filter, gravity-aligned vertical/horizontal projection, 3D jerk, zero-crossing rate, and `0.5–1.5 / 1.5–3.0 / 3.0+ Hz` multi-band FFT + $\log_2$ spectral entropy. Tested across **62 windows (2,232 feature values)** — measured max absolute diff: **`0.000e+00`** (bit-exact IEEE-754 parity).
- **Exact 72-Feature Schema Match:** `backend.features.FUSED_72_COLS == bundle["features"] == list(bundle["model"].feature_names_in_)` (`True`, length `72`).
- **Zero NaNs / Zero Infs:** Verified across 10 extreme edge cases (`all_zeros`, pure gravity `[0, ±9.81, 0]`, `1e-12` / `1e-300` constants & noise, `1e6`–`1e150` large amplitudes, single-axis spikes) — **`0` NaNs, `0` Infs**.
- **180° Phone-Flip Invariance:** Verified across all 4 sign flips (`(-x,-y,z)`, `(-x,y,-z)`, `(x,-y,-z)`, `(-x,-y,-z)`) on **232 windows × 4 flips = 928 checks** — measured max absolute diff: **`0.000e+00`** (`<< 1e-9` requirement).
- **Pytest (`backend/features.py`):** **3/3 passed** in `2.18s`.

### Role 2: API & Runtime Tester — **PASS (after `pytest.ini` fix)**
Live `uvicorn backend.app:app --host 127.0.0.1 --port 7860` runtime test:
- `GET /` → **HTTP `200`** (`text/html; charset=utf-8`, valid HTML).
- `GET /api/health` → **HTTP `200`** (`model_loaded: true`, `num_features: 72`, 5 classes).
- `GET /api/metrics` → **HTTP `200`**, dict-identical to `artifacts/metrics_summary.json`.
- `POST /api/predict` → **HTTP `200`** across all 5 realistic 100-sample 20 Hz payloads (`~4.7–5.6 ms` server inference), exact key schema `{predicted_activity, confidence, probabilities, inference_ms}`, probability sums within `0.0001` of `1.0`, bit-exact identical probabilities under 3-axis 180° flips, and **HTTP `422`** on short (`<100` sample) payloads.
- `POST /api/predict-csv` → **HTTP `200`** verified across:
  - 20 Hz `Accelerometer.csv` + `Gyroscope.csv` (300 rows → `5` windows, prob sums `0.9999–1.0`, `resampled_to_20hz: false`).
  - 100 Hz Sensor-Logger CSV (`1500` rows → auto-resampled to `20 Hz`, `5` windows, `resampled_to_20hz: true`).
  - Phyphox-style headers (`Acceleration x (m/s^2)` / `Gyroscope x (rad/s)`) → `5` windows, `200 OK`.
- **Clean Server Teardown:** Confirmed `uvicorn` exited cleanly with no lingering listener on port `7860`.

### Role 3: Frontend & Deployment Auditor — **PASS**
- **iOS & Android Motion Sensors:** Proper user-gesture `DeviceMotionEvent.requestPermission()` flow, granted/denied/rejected handling, HTTPS secure-context warning, `accelerationIncludingGravity` (m/s²), and `rotationRate` converted from `deg/s` to `rad/s` (`* Math.PI / 180`).
- **Live Windowing & Desktop Simulator:** `20 Hz` (`50 ms`) sampling, `100`-sample (`5s`) window, `50`-sample (`50%`) overlap, live Chart.js 3-axis waveforms, real `/api/predict` inference for all 5 simulated activities, and a **Flip Phone 180°** live invariance switch.
- **Zero Hardcoded Metrics:** Full scan of `frontend/index.html` confirmed **zero** hardcoded metrics; all KPIs, confusion matrix cells, per-class metrics, Spark model benchmarks, TXT vs. Parquet storage/latency charts, sensor ablation, streaming throughput, and data leakage figures load dynamically from `GET /api/metrics`.
- **Frontend JS & DOM Integrity:** `node --input-type=commonjs --check` passed (`exit 0`); all 69 DOM IDs verified present.
- **Docker & HF Spaces Readiness:** `Dockerfile` uses `python:3.10-slim`, non-root UID `1000` user, pins `scikit-learn==1.6.1` (zero unpickle warnings), exposes port `7860`, and matches HF Spaces YAML frontmatter in `README.md`.

---

## 3. Defects & Hardening Items Found and Fixed Automatically

| # | Reviewer | Finding | Fix Applied | Re-Test Result |
|---|---|---|---|---|
| 1 | API & Runtime Tester | Direct `pytest tests/test_api.py` raised `ModuleNotFoundError: No module named 'backend'` without `pythonpath` config | Added `pytest.ini` (`pythonpath = .`, `testpaths = backend tests`) | `pytest tests/test_api.py` (**6/6 passed**), `pytest backend/features.py` (**3/3 passed**), bare `pytest` (**9/9 passed**) |
| 2 | Frontend & Deployment Auditor | `.dockerignore` used top-level `__pycache__/` and `*.pyc` (missing nested `backend/__pycache__/`) | Updated `.dockerignore` to `**/__pycache__/` and `**/*.pyc` | Verified clean Docker ignore rules |
| 3 | Math & Parity Reviewer | `extract_sliding_window_features()` did not validate equal axis lengths or finite inputs | Added equal-length & `np.isfinite` validation in `backend/features.py` | **3/3** feature tests passed |
| 4 | Frontend & Deployment Auditor | 3 minor UI edge cases: uncancelled 2.2s no-motion timeout on stop, partial-buffer 180° flip during warmup, direct `.json()` on CSV error & fixed ablation Y-axis bounds | Cleared `noMotionTimer` in `stopStreaming()`, flipped buffered points whenever `accBuffer.length > 0`, added `.catch()` JSON fallback in `submitCsvFiles()`, switched ablation Y-axis to `suggestedMin/suggestedMax` | `node --check` exit `0` |

---

## 4. Morning Launch & Deployment Quickstart

### Run Locally (Windows PowerShell)
```powershell
# 1. Run full test suite
.\.venv\Scripts\pytest.exe -v

# 2. Start the web app on port 7860
.\.venv\Scripts\uvicorn.exe backend.app:app --host 0.0.0.0 --port 7860 --reload
```
Open **http://localhost:7860** in your browser. Use **Tab 1 → Simulate Activity** (and toggle **Flip Phone 180°**) to test live inference on desktop.

### Run via Docker
```bash
docker build -t mobile-har-group16 .
docker run -p 7860:7860 mobile-har-group16
```

### Free HTTPS Deployment on Hugging Face Spaces (Required for Smartphone `DeviceMotionEvent`)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space) and create a **Docker (Blank)** Space.
2. Push this repository (`Dockerfile`, `.dockerignore`, `requirements.txt`, `README.md`, `backend/`, `frontend/`, `artifacts/`) to the Space repo.
3. Hugging Face automatically reads the YAML frontmatter in `README.md` (`sdk: docker`, `app_port: 7860`), builds the container, and serves it over **free HTTPS**.
4. Open the Space HTTPS URL on an iOS or Android phone, open **Tab 1 — Live Phone Sensor Demo**, tap **Start Phone Sensors (iOS / Android)**, grant motion permission, and watch live activity predictions.
