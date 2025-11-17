import torch
import joblib
import numpy as np
from src.model import LinearRegressionModel

def load_model(model_path="saved_models/model.pth", scaler_path="saved_models/scaler.pkl"):
    # Load scaler
    scaler = joblib.load(scaler_path)

    # Init model
    model = LinearRegressionModel(in_features=scaler.mean_.shape[0])
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    return model, scaler


def predict(model, scaler, features: list[float]):
    arr = np.array(features).reshape(1, -1)
    arr = scaler.transform(arr)

    x = torch.tensor(arr, dtype=torch.float32)
    y = model(x)
    return float(y.item())
