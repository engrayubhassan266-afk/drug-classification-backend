from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

# =====================================================
# FastAPI App
# =====================================================

app = FastAPI(
    title="Drug Classification API",
    version="1.0.0",
    description="Predict the recommended drug based on patient information."
)

# =====================================================
# Load Model Files
# =====================================================

BASE_DIR = os.path.dirname(__file__)

model = joblib.load(os.path.join(BASE_DIR, "drug_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "drug_scaler.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "drug_columns.pkl"))

# =====================================================
# Request Schema
# =====================================================

class PatientData(BaseModel):
    age: float
    na_to_k: float
    sex: str
    bp: str
    cholesterol: str

# =====================================================
# Preprocessing
# =====================================================

def preprocess(age, na_to_k, sex, bp, cholesterol):

    row = {
        "Age": age,
        "Na_to_K": na_to_k,
        "Sex_M": 1 if sex.upper() == "M" else 0,
        "BP_LOW": 1 if bp.upper() == "LOW" else 0,
        "BP_NORMAL": 1 if bp.upper() == "NORMAL" else 0,
        "Cholesterol_NORMAL": 1 if cholesterol.upper() == "NORMAL" else 0,
    }

    df = pd.DataFrame([row])

    df = df[columns]

    return df

# =====================================================
# Routes
# =====================================================

@app.get("/")
def home():
    return {
        "status": "success",
        "message": "Drug Classification API is running successfully."
    }


@app.post("/predict")
def predict(data: PatientData):

    input_df = preprocess(
        data.age,
        data.na_to_k,
        data.sex,
        data.bp,
        data.cholesterol
    )

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)

    return {
        "status": "success",
        "patient": {
            "age": data.age,
            "na_to_k": data.na_to_k,
            "sex": data.sex,
            "bp": data.bp,
            "cholesterol": data.cholesterol
        },
        "predicted_drug": prediction[0]
    }