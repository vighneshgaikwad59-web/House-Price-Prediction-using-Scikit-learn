import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="California House Price API")

model = joblib.load(r"C:\Users\vigne\OneDrive\Desktop\hosuing\house_model.joblib")
feature = joblib.load(r"C:\Users\vigne\OneDrive\Desktop\hosuing\house_feature.joblib")

MAE_USD = 39000   # average error from training


# input schema
class HouseFeatures(BaseModel):
    MedInc:     float = Field(gt=0,  description="Median income in the block (in $10,000s)")
    # gt=0 means the value must be greater than 0
    HouseAge:   float = Field(ge=0,   description="Average age of houses in the block (years)")
    AveRooms:   float = Field(gt=0,   description="Average number of rooms per household")
    AveBedrms:  float = Field(gt=0,   description="Average number of bedrooms per household")
    Population: float = Field(gt=0,   description="Total population of the block")
    AveOccup:   float = Field(gt=0,   description="Average number of people per household")
    Latitude:   float = Field(ge=32, le=42,     description="Latitude of the block")
    Longitude:  float = Field(ge=-125, le=-114, description="Longitude of the block")


# home
@app.get("/")
def home():
    return {
        "message": "california house prediction api",
        "status": "running",
        "endpoint": "send POST request to /predict"
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "feature": list(feature),
        "avg_error": "$39,000"
    }


# predict
@app.post("/predict")
def predict(house: HouseFeatures):
    try:
        input_data = pd.DataFrame([house.model_dump()])
        input_data = input_data[list(feature)]      # same column order as training

        predicted = float(model.predict(input_data)[0])   # example: 4.52
        price_usd = predicted * 100000                    # example: 452,000

        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_short": f"${predicted:.2f} hundred thousand",
            "confidence_range": f"${price_usd - MAE_USD:,.0f} to ${price_usd + MAE_USD:,.0f}",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))