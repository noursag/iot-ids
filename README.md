# IoT Intrusion Detection System (ML Project)

## Overview

This project implements a Machine Learning-based Intrusion Detection System (IDS) for IoT network traffic using the CICIoT2023 dataset.

The system includes:

- Data preprocessing pipeline
- LightGBM multiclass model (final model)
- Real-time prediction API (FastAPI)
- Streaming simulation
- Drift monitoring

---

## Run with Docker

### 1. Build the image

```bash
docker build -t iot-ids .
```

2. Run the container
   docker run -p 8000:8000 iot-ids

Access the API
API docs:
http://localhost:8000/docs
Health check:
http://localhost:8000/health

Features
34-class intrusion detection
Real-time predictions
Alert system (Benign vs Attack)
Drift detection (KS test + Chi-square)
Streaming simulation

Final Model
Model: LightGBM (multiclass)
Macro-F1 ≈ 0.61
Attack Recall ≈ 0.67
Benign FPR ≈ 0.27

Project Structure
src/ → code (models, preprocessing, API, monitoring)
models/artifacts/ → trained models
data/ → datasets
notebooks/ → experiments
reports/ → outputs and metrics

Team
Nour El Saghir
Carla Youness
Reina Taher
