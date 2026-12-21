---
title: Mobile HAR WISDM 2019 & Apache Spark
emoji: 📱
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# Mobile Human Activity Recognition (HAR) using WISDM 2019 & Apache Spark

**CS-404 Big Data Analytics (Fall 2026) — NUST Balochistan Campus**  
**Group 16:** Khizer (41), Muhammad Idrees (42, CMS 511495)

A production-clean full-stack web application and reproducible Big Data ML pipeline for **5-class smartphone Human Activity Recognition** (`Walking`, `Jogging`, `Stairs`, `Sitting`, `Standing`) built on the **WISDM 2019 Smartphone Dataset** (`8,279,115` sensor rows across 51 subjects) using an **Apache Spark Medallion Lakehouse** (Bronze → Silver Snappy Parquet → Gold Orientation-Invariant DSP) and served via **FastAPI** with live smartphone `DeviceMotionEvent` / W3C Sensor API inference.

---

## System Architecture

![End-to-End System Architecture](report/fig1_system_architecture.png)

---

## Live Web Interface Screenshots

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Tab 1 — Live Phone Sensor Demo &amp; Desktop Simulator</strong><br />
      <img src="report/ui_tab1_live.png" alt="Tab 1 Live Phone Sensor Demo" width="100%" />
      <sub>20 Hz rolling 5s waveforms, iOS <code>requestPermission()</code>, 4-tier Gyroscope + W3C Sensor APIs, Hold Mode 3D gravity alignment, and 180° flip invariance toggle.</sub>
    </td>
    <td width="50%" valign="top">
      <strong>Tab 2 — Evaluation &amp; Confusion Matrix</strong><br />
      <img src="report/ui_tab2_eval.png" alt="Tab 2 Evaluation and Confusion Matrix" width="100%" />
      <sub>Interactive 5×5 subject-independent confusion matrix (Counts / Row % toggle), per-class Precision/Recall/F1 chart, and Spark MLlib comparison from <code>/api/metrics</code>.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Tab 3 — Big Data Benchmarks &amp; Leakage Proof</strong><br />
      <img src="report/ui_tab3_bench.png" alt="Tab 3 Big Data Benchmarks and Leakage Proof" width="100%" />
      <sub>Raw TXT vs. Silver Parquet compression (2.46×) &amp; query speedup (8.96×), sensor ablation, Spark Structured Streaming (44.3 win/s), and +19.80% leakage gap.</sub>
    </td>
    <td width="50%" valign="top">
      <strong>Tab 4 — Batch Smartphone CSV Upload</strong><br />
      <img src="report/ui_tab4_csv.png" alt="Tab 4 Upload Phone CSV" width="100%" />
      <sub>Drag-and-drop <code>Accelerometer.csv</code> + <code>Gyroscope.csv</code> (Sensor Logger, Phyphox, Physics Toolbox, WISDM), auto-resampling (&gt;28 Hz → 20 Hz), and majority vote.</sub>
    </td>
  </tr>
</table>

---

## Key Highlights & Verified Benchmarks

All metrics in the web dashboard are loaded dynamically from [`artifacts/metrics_summary.json`](artifacts/metrics_summary.json) via `GET /api/metrics`:

| Benchmark / Metric | Verified Result |
|---|---|
| **Clean Silver Rows (Bronze → Silver)** | `8,279,115` rows (`0` quarantined) |
| **Storage Compression (TXT → Parquet)** | `456.2 MB` → `185.48 MB` (**2.46× smaller**) |
| **Query Speedup (TXT vs. Silver Parquet)** | `19.69 s` → `2.20 s` (**8.96× faster**) |
| **Gold DSP Pipeline (72-feat Pandas UDF)** | `137.2 s` end-to-end |
| **Spark Structured Streaming Throughput** | `44.3 windows/sec` (`200` windows in `4.51 s`) |
| **Best Spark MLlib Model (Subject-Independent)** | **Logistic Regression — 80.29% Acc / 79.53% Weighted F1** |
| **Sensor Fusion Ablation** | Accel Only `74.76%` · Gyro Only `74.36%` · **Fused 72-feat `76.93%`** |
| **Data Leakage Proof** | Random Split `96.73%` vs. Subject-Independent `76.93%` (**+19.80% fake inflation**) |

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="report/fig3_confusion_matrix.png" alt="Subject-Independent Confusion Matrix" width="100%" />
    </td>
    <td width="50%" valign="top">
      <img src="report/fig5_ablation_and_leakage.png" alt="Sensor Fusion Ablation and Data Leakage Proof" width="100%" />
    </td>
  </tr>
</table>

---

## Orientation-Invariant 72-Feature DSP Pipeline

`backend/features.py` reproduces the exact `compute_36_orientation_invariant_features()` pipeline from [`notebooks/Muhammad_Idrees_511495_Group16_BDA_Mobile_HAR_WISDM_v2.ipynb`](notebooks/Muhammad_Idrees_511495_Group16_BDA_Mobile_HAR_WISDM_v2.ipynb) for both Accelerometer (36 features) and Gyroscope (36 features) over 5-second windows (`100` samples @ `20 Hz`, `50%` overlap):

1. **3rd-Order 0.5 Hz Butterworth Low-Pass (`filtfilt`)**: Splits raw sensor axes into Gravity ($\mathbf{g}$) and Body Motion ($\mathbf{b} = \mathbf{a} - \mathbf{g}$).
2. **Orientation-Flip-Safe Gravity & Spread**: Absolute axis means, sorted gravity components (`grav_abs_max/mid/min`), tilt angle from vertical, and sorted axis standard deviations.
3. **Gravity-Aligned Vertical vs. Horizontal Projection**: Projects $\mathbf{b}$ onto $\hat{\mathbf{g}}$ to isolate vertical lift (`Stairs`) from horizontal swing (`Walking`) regardless of pocket orientation.
4. **3D Jerk & Multi-Band FFT**: Rate of change of body motion ($\Delta \mathbf{b}/\Delta t$), zero-crossing rate, Low (`0.5–1.5 Hz`), Mid (`1.5–3.0 Hz`), and High (`3.0–10.0 Hz`) spectral energies, dominant frequency, and Shannon spectral entropy ($\log_2$).

Verified by automated tests to maintain **exact bit-for-bit notebook parity (`0.000e+00`)**, **180° phone-flip invariance (`max diff = 0.000e+00 < 1e-9`)**, and **zero NaNs**.

---

## Repository Structure

```text
.
├── artifacts/
│   ├── metrics_summary.json          # Verified PySpark benchmarks, ablation & confusion matrix
│   └── phone_har_model.joblib        # Trained 5-class scikit-learn Pipeline (72 features)
├── backend/
│   ├── __init__.py
│   ├── app.py                        # FastAPI server (/, /api/health, /api/metrics, /api/predict, /api/predict-csv)
│   └── features.py                   # Exact 36×2=72 orientation-invariant DSP pipeline + pytest unit tests
├── frontend/
│   └── index.html                    # Responsive 4-tab UI (Tailwind CSS + Chart.js + DeviceMotionEvent)
├── notebooks/
│   └── Muhammad_Idrees_511495_Group16_BDA_Mobile_HAR_WISDM_v2.ipynb
├── report/
│   ├── main.tex                      # Complete Overleaf LaTeX report (NUST logo + 9 figures)
│   └── *.png                         # Architecture, 300-DPI benchmark charts & live UI screenshots
├── tests/
│   └── test_api.py                   # FastAPI endpoint, CSV & hand-held alignment tests
├── Dockerfile                        # Port 7860 container ready for Hugging Face Spaces (HTTPS)
├── pytest.ini
├── report_overleaf.zip               # 1-click upload bundle for Overleaf
├── requirements.txt
├── VERIFICATION_REPORT.md
└── README.md
```

---

## Local Setup & Running

### 1. Clone, Create Virtual Environment & Install Dependencies
```bash
git clone https://github.com/idrees192/wisdm-mobile-har-spark-fastapi.git
cd wisdm-mobile-har-spark-fastapi

python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit & API Tests (10/10 Passing)
```bash
pytest -v
```

### 3. Start the Web Application
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 7860 --reload
```
Open **http://localhost:7860** in your browser.

---

## Docker & Free HTTPS Deployment (Hugging Face Spaces)

Mobile browsers (iOS Safari and Android Chrome) **require HTTPS** to grant access to live `DeviceMotionEvent` sensors. This repository includes a ready-to-deploy `Dockerfile` configured for port `7860` and Hugging Face Spaces YAML metadata at the top of this README:

### Build & Run Locally with Docker
```bash
docker build -t mobile-har-group16 .
docker run -p 7860:7860 mobile-har-group16
```

### Deploy Free on Hugging Face Spaces (HTTPS)
1. Create a new **Space** on [huggingface.co/spaces](https://huggingface.co/spaces) and select **Docker → Blank** as the SDK.
2. Push this repository (`Dockerfile`, `.dockerignore`, `requirements.txt`, `backend/`, `frontend/`, `artifacts/`, `README.md`) to your Space repo.
3. Hugging Face automatically builds the container on port `7860` and serves it over **free HTTPS**.
4. Open the Space URL on your smartphone, go to **Tab 1 — Live Phone Sensor Demo**, tap **Start Phone Sensors (iOS / Android)**, grant Motion & Orientation permission, and watch live activity recognition in real time.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the 4-tab web application (`frontend/index.html`) |
| `GET` | `/api/health` | Returns model status, feature count (`72`), classes, and window config |
| `GET` | `/api/metrics` | Returns verified PySpark benchmarks & evaluation JSON from `artifacts/metrics_summary.json` |
| `POST` | `/api/predict` | Accepts `{ "accel": [{"x","y","z"}, ...], "gyro": [{"x","y","z"}, ...], "placement_mode": "auto" }` (`>= 100` samples @ 20 Hz); returns `{ predicted_activity, confidence, probabilities, inference_ms }` |
| `POST` | `/api/predict-csv` | Multipart form upload (`accel_file`, `gyro_file`) returning window-by-window predictions and majority vote |
