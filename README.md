# 🚀 IoT Intrusion Detection System (IDS)

A Machine Learning-based system for detecting cyber attacks in IoT network traffic, with real-time monitoring and drift detection.

---

## 📌 Project Overview

This project builds an end-to-end Intrusion Detection System capable of:

- Classifying network traffic into multiple attack types
- Distinguishing between **Benign vs Attack traffic**
- Running in **real-time simulation**
- Monitoring system behavior over time

---

## 🧠 Problem

IoT networks generate massive traffic with:

- Highly **imbalanced data** (Benign dominates)
- Many **attack classes (multi-class complexity)**

👉 Goal:

- Reduce **False Positive Rate (FPR) on Benign traffic**
- Maintain strong **attack detection (recall)**

---

## ⚙️ Pipeline

1. Data ingestion & validation
2. Feature preprocessing (imputation + scaling)
3. Model training
4. Evaluation
5. Streaming simulation
6. Monitoring (drift + alert rate)

---

## 🤖 Models Tried

### 1. Logistic Regression (Baseline)

- Very poor performance
- Could not handle class imbalance

---

### 2. Random Forest

- Better performance
- Still high False Positive Rate

---

### 3. LightGBM ✅ (Best model)

- Best overall balance
- Higher recall on attacks
- Faster training

---

### 4. Threshold Tuning

- Tried adjusting probability thresholds
- ❌ Did NOT significantly improve results

---

### 5. Hierarchical Model

- Stage 1: Binary (Benign vs Attack)
- Stage 2: Multi-class attack classifier

👉 Idea:
Reduce false positives first, then classify attacks

❌ Result:

- Worse macro-F1
- Did not improve FPR enough

---

## 📊 Key Results

| Model               | Macro-F1 | Weighted-F1 | Benign FPR | Attack Recall |
| ------------------- | -------- | ----------- | ---------- | ------------- |
| Logistic Regression | very low | very low    | very high  | very low      |
| Random Forest       | ~0.61    | ~0.79       | ~0.26      | ~0.66         |
| LightGBM            | ~0.61    | ~0.79       | ~0.26      | ~0.67         |
| Hierarchical        | ~0.46    | ~0.68       | ~0.32      | ~0.47         |

---

## ⚠️ Key Insight

👉 Main challenge was:

**Class imbalance + multi-class complexity**

- Increasing benign data helped slightly
- But did NOT solve the core problem

---

## 📡 Streaming Simulation

- Simulated real-time network traffic
- Processed data in batches
- Generated alerts

---

## 📈 Monitoring System

- Feature drift detection (KS test)
- Prediction drift detection (Chi-square)
- Alert rate tracking

---

## 🐳 Docker Usage

### Build image

```bash
docker build -t iot-ids .
```

Run container
docker run -p 8000:8000 iot-ids
Access API

👉 http://localhost:8000/docs

📂 Project Structure
src/ → core code
notebooks/ → experiments
reports/ → results & plots
Dockerfile → container setup
README.md → documentation

👥 Team Members
Nour El Saghir
Carla Youness
Reina Taher

🎯 Conclusion
LightGBM performed best
Threshold tuning had minimal impact
Hierarchical approach did not improve performance
Future work: better handling of imbalance + feature engineering
