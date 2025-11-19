from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from src.inference import load_model, predict

# -------------------------
# App Metadata
# -------------------------

app = FastAPI(
    title="California Housing Price Predictor",
    description="Predicts median house price based on 8 input features using a trained linear regression model.",
    version="1.0.0"
)

# -------------------------
# Request Body Schema
# -------------------------

class HouseData(BaseModel):
    MedInc: float = Field(..., description="Median income in block (in tens of thousands of dollars)", example=8.3252)
    HouseAge: float = Field(..., description="Median house age in years", example=41.0)
    AveRooms: float = Field(..., description="Average number of rooms per household", example=6.98)
    AveBedrms: float = Field(..., description="Average number of bedrooms per household", example=1.02)
    Population: float = Field(..., description="Population of block", example=322)
    AveOccup: float = Field(..., description="Average house occupancy", example=2.55)
    Latitude: float = Field(..., description="Latitude coordinate", example=37.88)
    Longitude: float = Field(..., description="Longitude coordinate", example=-122.23)

    # --------- Validation ----------
    @field_validator("MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup")
    def positive_values_only(cls, value):
        if value <= 0:
            raise ValueError("Field must be a positive value")
        return value

    @field_validator("Latitude")
    def validate_lat(cls, value):
        if not (32 <= value <= 42):
            raise ValueError("Latitude must be between 32 and 42 (California range)")
        return value

    @field_validator("Longitude")
    def validate_lon(cls, value):
        if not (-125 <= value <= -114):
            raise ValueError("Longitude must be between -125 and -114 (California range)")
        return value


# -------------------------
# Load Model Once on Startup
# -------------------------

model, scaler = load_model()
MODEL_VERSION = "v1.0.0"
START_TIME = datetime.now().isoformat()

# -------------------------
# API Endpoint
# -------------------------

@app.post("/predict", summary="Predict House Price")
def predict_price(data: HouseData):
    # Log incoming request
    print(f"[{datetime.now().isoformat()}] Incoming request: {data.dict()}")

    features = [
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]

    prediction = predict(model, scaler, features)

    response = {
        "predicted_price": int(prediction * 10000),
        "currency": "USD",
        "model_version": MODEL_VERSION,
        "timestamp": datetime.now().isoformat()
    }

    print(f"[{datetime.now().isoformat()}] Response: {response}")

    return response
