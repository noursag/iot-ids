"""
src/serving/app.py  —  Step 6
FastAPI inference service. Loads the trained pipeline once at startup
and serves predictions via POST /predict.

Run with:
    uvicorn src.serving.app:app --reload --port 8000
"""

import json
import time
import pathlib
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.serving.schemas import FlowRecord, Prediction, HealthResponse
from src.monitoring.drift import DriftMonitor
from src.monitoring.alerts import AlertRateMonitor

# ── Configuration ───────────────────────────────────────────────────────────
MODEL_VERSION   = "lgbm_v1"           # which pipeline to load
ARTIFACTS_DIR   = pathlib.Path("models/artifacts")
REFERENCE_DIR   = pathlib.Path("data/reference")
BENIGN_LABEL    = "Benign"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── App init ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="IoT Intrusion Detection Service",
    description="Returns attack/benign classification for network flow records.",
    version="1.0.0",
)

# ── Load artifacts at startup ────────────────────────────────────────────────
pipeline     = None
feature_cols = None
drift_mon    = None
alert_mon    = None


@app.on_event("startup")
def load_artifacts() -> None:
    global pipeline, feature_cols, drift_mon, alert_mon

    pkl_path = ARTIFACTS_DIR / f"pipeline_{MODEL_VERSION}.pkl"
    if not pkl_path.exists():
        raise RuntimeError(f"Pipeline not found: {pkl_path}. Run training first.")

    pipeline = joblib.load(pkl_path)
    log.info("Pipeline loaded: %s", pkl_path)

    with open(ARTIFACTS_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)
    log.info("Feature columns loaded: %d features", len(feature_cols))

    # Initialise monitors
    stats_path = REFERENCE_DIR / "train_stats.json"
    drift_mon  = DriftMonitor(stats_path, window_size=500)
    alert_mon  = AlertRateMonitor(baseline_rate=0.05, window_size=1000)
    log.info("Monitoring ready")


# ── Middleware: log every request latency ────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    ms = (time.time() - start) * 1000
    log.info("%s %s  %.1f ms  status=%d",
             request.method, request.url.path, ms, response.status_code)
    return response


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness check — confirms the model is loaded."""
    return HealthResponse(
        status="ok",
        model_version=MODEL_VERSION,
        feature_count=len(feature_cols),
    )


@app.post("/predict", response_model=Prediction)
def predict(record: FlowRecord) -> Prediction:
    """
    Accept a JSON feature vector, run it through the pipeline,
    and return the predicted class with probabilities.

    Why return probabilities and not just the class label?
    Downstream alerting systems can apply their own confidence threshold.
    A SOC analyst may treat p=0.99 DDoS differently from p=0.61 DDoS.
    """
    # Align incoming features to the training column order.
    # Missing features default to NaN (the pipeline's imputer handles them).
    try:
        X = pd.DataFrame([record.features]).reindex(columns=feature_cols)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature alignment failed: {e}")

    pred_class = pipeline.predict(X)[0]
    proba_raw  = pipeline.predict_proba(X)[0]
    proba      = {cls: round(float(p), 4)
                  for cls, p in zip(pipeline.classes_, proba_raw)}
    confidence = proba[pred_class]
    is_alert   = pred_class != BENIGN_LABEL

    # Feed monitors
    drift_mon.add(X)
    alert_mon.add(is_alert)

    # Log any drift or rate warnings
    drift_warning = drift_mon.check()
    rate_warning  = alert_mon.check()
    if drift_warning:
        log.warning("DRIFT DETECTED: %s", drift_warning)
    if rate_warning:
        log.warning("ALERT RATE SPIKE: %s", rate_warning)

    if is_alert:
        log.info("ALERT  class=%s  confidence=%.3f", pred_class, confidence)

    return Prediction(
        predicted_class=pred_class,
        probabilities=proba,
        alert=is_alert,
        confidence=confidence,
    )


@app.get("/monitoring/drift")
def get_drift_status() -> dict:
    """Return the latest drift check result."""
    return drift_mon.latest_result or {"status": "no data yet"}


@app.get("/monitoring/alert-rate")
def get_alert_rate() -> dict:
    """Return the current rolling alert rate."""
    return {
        "current_rate": round(alert_mon.current_rate(), 4),
        "baseline_rate": alert_mon.baseline_rate,
        "window_size": alert_mon.window_size,
    }