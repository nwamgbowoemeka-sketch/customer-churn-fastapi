from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, field_validator
from xgboost import XGBClassifier


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Customer churn prediction using XGBoost",
    version="1.2.0"
)


# =====================================================
# 2. LOAD TRAINED MODEL AND PREPROCESSING FILES
# =====================================================

model = XGBClassifier()

model.load_model(
    str(BASE_DIR / "xgboost_model.json")
)

feature_columns = list(
    joblib.load(BASE_DIR / "feature_columns_30.joblib")
)

scaler = joblib.load(
    BASE_DIR / "scaler_30.joblib"
)

num_imputer = joblib.load(
    BASE_DIR / "numerical_imputer_30.joblib"
)

cat_imputer = joblib.load(
    BASE_DIR / "categorical_imputer_30.joblib"
)

numerical_cols = list(num_imputer.feature_names_in_)
categorical_cols = list(cat_imputer.feature_names_in_)


# =====================================================
# 3. VERIFY MODEL AND PREPROCESSING COMPATIBILITY
# =====================================================

if model.get_booster().feature_names != feature_columns:
    raise RuntimeError(
        "XGBoost model features do not match saved feature columns."
    )

if list(scaler.feature_names_in_) != feature_columns:
    raise RuntimeError(
        "Scaler features do not match saved feature columns."
    )

EXPECTED_NUMERICAL = [
    "AccountID",
    "Tenure",
    "City_Tier",
    "CC_Contacted_LY",
    "Service_Score",
    "Account_user_count",
    "CC_Agent_Score",
    "rev_per_month",
    "Complain_ly",
    "rev_growth_yoy",
    "coupon_used_for_payment",
    "Day_Since_CC_connect",
    "cashback"
]

EXPECTED_CATEGORICAL = [
    "Payment",
    "Gender",
    "account_segment",
    "Marital_Status",
    "Login_device"
]

if numerical_cols != EXPECTED_NUMERICAL:
    raise RuntimeError(
        "Numerical imputer columns do not match expected columns."
    )

if categorical_cols != EXPECTED_CATEGORICAL:
    raise RuntimeError(
        "Categorical imputer columns do not match expected columns."
    )


# =====================================================
# 4. TRAINING-TIME CATEGORICAL VALUES
# =====================================================

TRAINING_CATEGORIES = {
    "Payment": [
        "Cash on Delivery",
        "Credit Card",
        "Debit Card",
        "E wallet",
        "UPI"
    ],
    "Gender": [
        "F",
        "Female",
        "M",
        "Male"
    ],
    "account_segment": [
        "HNI",
        "Regular",
        "Regular +",
        "Regular Plus",
        "Super",
        "Super +",
        "Super Plus"
    ],
    "Marital_Status": [
        "Divorced",
        "Married",
        "Single"
    ],
    "Login_device": [
        "&&&&",
        "Computer",
        "Mobile"
    ]
}


# =====================================================
# 5. CUSTOMER INPUT SCHEMA
# =====================================================

class CustomerData(BaseModel):

    model_config = ConfigDict(extra="forbid")

    AccountID: int

    Tenure: float | None = None
    City_Tier: float | None = None
    CC_Contacted_LY: float | None = None

    Payment: str | None = None
    Gender: str | None = None

    Service_Score: float | None = None
    Account_user_count: float | None = None

    account_segment: str | None = None

    CC_Agent_Score: float | None = None

    Marital_Status: str | None = None

    rev_per_month: float | None = None
    Complain_ly: float | None = None
    rev_growth_yoy: float | None = None
    coupon_used_for_payment: float | None = None
    Day_Since_CC_connect: float | None = None
    cashback: float | None = None

    Login_device: str | None = None

    @field_validator(*EXPECTED_CATEGORICAL)
    @classmethod
    def validate_category(cls, value, info):

        if value is None:
            return value

        allowed = TRAINING_CATEGORIES[info.field_name]

        if value not in allowed:
            raise ValueError(
                f"Invalid category for {info.field_name}. "
                f"Allowed values: {allowed}"
            )

        return value


# =====================================================
# 6. HOME ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running",
        "model": "XGBoost",
        "status": "healthy",
        "features": len(feature_columns)
    }


# =====================================================
# 7. HEALTH ENDPOINT
# =====================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "feature_count": len(feature_columns),
        "prediction_endpoint_ready": True
    }


# =====================================================
# 8. CUSTOMER CHURN PREDICTION ENDPOINT
# =====================================================

@app.post("/predict")
def predict(customer: CustomerData):

    try:

        # ---------------------------------------------
        # Step 1: Convert customer input to DataFrame
        # ---------------------------------------------

        data = pd.DataFrame([
            customer.model_dump()
        ])

        # ---------------------------------------------
        # Step 2: Convert numerical columns
        # ---------------------------------------------

        for col in numerical_cols:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        # ---------------------------------------------
        # Step 3: Numerical imputation
        # ---------------------------------------------

        data[numerical_cols] = num_imputer.transform(
            data[numerical_cols]
        )

        # ---------------------------------------------
        # Step 4: Categorical imputation
        # ---------------------------------------------

        data[categorical_cols] = cat_imputer.transform(
            data[categorical_cols]
        )

        # ---------------------------------------------
        # Step 5: Apply training-time categories
        # ---------------------------------------------

        for col in categorical_cols:

            data[col] = pd.Categorical(
                data[col],
                categories=TRAINING_CATEGORIES[col]
            )

        # ---------------------------------------------
        # Step 6: One-hot encoding
        # ---------------------------------------------

        encoded = pd.get_dummies(
            data,
            columns=categorical_cols,
            drop_first=True
        )

        # ---------------------------------------------
        # Step 7: Align the 30 model features
        # ---------------------------------------------

        encoded = encoded.reindex(
            columns=feature_columns,
            fill_value=0
        ).astype(float)

        # ---------------------------------------------
        # Step 8: Scale customer features
        # ---------------------------------------------

        scaled = pd.DataFrame(
            scaler.transform(encoded),
            columns=feature_columns
        )

        # ---------------------------------------------
        # Step 9: Predict customer churn
        # ---------------------------------------------

        prediction = int(
            model.predict(scaled)[0]
        )

        probability = float(
            model.predict_proba(scaled)[0][1]
        )

        # ---------------------------------------------
        # Step 10: Return prediction
        # ---------------------------------------------

        return {
            "AccountID": customer.AccountID,
            "churn_prediction": prediction,
            "churn_probability": round(probability, 4),
            "prediction_label": (
                "Likely to Churn"
                if prediction == 1
                else "Not Likely to Churn"
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Prediction processing failed."
        ) from error