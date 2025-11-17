# 🏡 California Housing Price Predictor

**PyTorch + FastAPI | ML Engineering Project**

A production-ready machine learning service that predicts California housing prices using a **custom-built Linear Regression model** (implemented from scratch without `nn.Linear`) and exposes predictions through a FastAPI REST API.

---

## 🎯 Project Overview

This project demonstrates end-to-end ML engineering skills:

- ✅ **PyTorch Fundamentals** – Custom model implementation without high-level abstractions
- ✅ **Training Pipeline** – Data processing, model training, and validation
- ✅ **Model Serialization** – Saving and loading trained models and scalers
- ✅ **Feature Scaling** – StandardScaler integration for inference
- ✅ **Production API** – FastAPI service with validation and logging
- ✅ **Best Practices** – Versioning, error handling, and documentation

Built on the **California Housing Dataset** for real-world price prediction.

---

## 📁 Project Structure

```
project_linear_regression/
│
├── api/
│   └── main.py                 # FastAPI inference service
│
├── notebooks/
│   └── training.ipynb          # Training workflow + visualizations
│
├── saved_models/
│   ├── model.pth               # Trained model weights
│   └── scaler.pkl              # StandardScaler for inference
│
├── src/
│   ├── dataset.py              # Custom dataset class
│   ├── inference.py            # Model loading + prediction logic
│   ├── model.py                # Linear regression (manual implementation)
│   └── train.py                # Training script
│
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Create Virtual Environment

```bash
conda create -n ml python=3.10
conda activate ml
```

### 2. Install Dependencies

```bash
# PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# API and ML utilities
pip install fastapi uvicorn scikit-learn joblib matplotlib
```

---

## 🎓 Training the Model

Run the training script to train the model and save artifacts:

```bash
python src/train.py
```

**Outputs:**
- `saved_models/model.pth` – Trained model weights
- `saved_models/scaler.pkl` – Feature scaler for preprocessing

**Training includes:**
- Data loading and preprocessing
- Custom linear regression training loop
- Loss visualization
- Model evaluation metrics

---

## 🌐 Running the API

### Start the FastAPI Server

```bash
python -m uvicorn api.main:app --reload
```

### Access Interactive Documentation

Open your browser and navigate to:

**Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📡 API Usage

### Endpoint

```
POST /predict
```

### Request Body Example

```json
{
  "MedInc": 8.3252,
  "HouseAge": 41.0,
  "AveRooms": 6.98,
  "AveBedrms": 1.02,
  "Population": 322,
  "AveOccup": 2.55,
  "Latitude": 37.88,
  "Longitude": -122.23
}
```

### Response Example

```json
{
  "predicted_price": "$37,749",
  "model_version": "v1.0.0",
  "timestamp": "2024-11-17T10:34:34.456679"
}
```

---

## 📊 Training Visuals

The training notebook (`notebooks/training.ipynb`) includes visualizations:

### Loss Curve
Training loss progression over epochs showing model convergence.

![Loss Curve](visuals/loss.png)

### Predicted vs Actual Prices
Scatter plot comparing model predictions against actual housing prices.

![Predicted vs Actual](visuals/pred_vs_real.png)

---

## 🔧 Features

| Feature | Description |
|---------|-------------|
| **Custom Model** | Linear regression built from scratch using PyTorch tensors |
| **Data Preprocessing** | StandardScaler for feature normalization |
| **Model Versioning** | Track model versions in API responses |
| **Error Handling** | Input validation and graceful error responses |
| **Logging** | Request/response logging for monitoring |
| **Interactive Docs** | Auto-generated API documentation with Swagger UI |

---

## 📝 Notes

- Model is trained on the California Housing dataset from `sklearn.datasets`
- Features are scaled using StandardScaler for consistent predictions
- API includes input validation using Pydantic models
- Timestamps are included for tracking prediction requests

---

## 🎯 Next Steps

Potential enhancements:
- Add more sophisticated models (Ridge, Lasso, Neural Networks)
- Implement model retraining pipeline
- Add Docker containerization
- Deploy to cloud (AWS/GCP/Azure)
- Add monitoring and metrics dashboards

---

**Built as part of ML Engineering learning track** 🚀