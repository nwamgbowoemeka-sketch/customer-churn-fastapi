from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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
model.load_model(str(BASE_DIR / "xgboost_model.json"))

feature_columns = list(joblib.load(BASE_DIR / "feature_columns_30.joblib"))
scaler = joblib.load(BASE_DIR / "scaler_30.joblib")
num_imputer = joblib.load(BASE_DIR / "numerical_imputer_30.joblib")
cat_imputer = joblib.load(BASE_DIR / "categorical_imputer_30.joblib")

numerical_cols = list(num_imputer.feature_names_in_)
categorical_cols = list(cat_imputer.feature_names_in_)


# =====================================================
# 3. VERIFY MODEL AND PREPROCESSING COMPATIBILITY
# =====================================================

if model.get_booster().feature_names != feature_columns:
    raise RuntimeError("XGBoost model features do not match saved feature columns.")

if list(scaler.feature_names_in_) != feature_columns:
    raise RuntimeError("Scaler features do not match saved feature columns.")

EXPECTED_NUMERICAL = [
    "AccountID", "Tenure", "City_Tier", "CC_Contacted_LY",
    "Service_Score", "Account_user_count", "CC_Agent_Score",
    "rev_per_month", "Complain_ly", "rev_growth_yoy",
    "coupon_used_for_payment", "Day_Since_CC_connect", "cashback"
]

EXPECTED_CATEGORICAL = [
    "Payment", "Gender", "account_segment", "Marital_Status", "Login_device"
]

if numerical_cols != EXPECTED_NUMERICAL:
    raise RuntimeError("Numerical imputer columns do not match expected columns.")

if categorical_cols != EXPECTED_CATEGORICAL:
    raise RuntimeError("Categorical imputer columns do not match expected columns.")


# =====================================================
# 4. TRAINING-TIME CATEGORICAL VALUES
# =====================================================

TRAINING_CATEGORIES = {
    "Payment": ["Cash on Delivery", "Credit Card", "Debit Card", "E wallet", "UPI"],
    "Gender": ["F", "Female", "M", "Male"],
    "account_segment": [
        "HNI", "Regular", "Regular +", "Regular Plus",
        "Super", "Super +", "Super Plus"
    ],
    "Marital_Status": ["Divorced", "Married", "Single"],
    "Login_device": ["&&&&", "Computer", "Mobile"]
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
            raise ValueError(f"Invalid category for {info.field_name}. Allowed: {allowed}")
        return value


# =====================================================
# 6. USER INTERFACE (SAFE PURE PYTHON BUILDER)
# =====================================================

def build_html_ui() -> str:
    LT = chr(60)
    sections = [
        ("1. Customer Profile", [
            ("AccountID", "Account ID *", "number", "e.g., 50001", True, None),
            ("Gender", "Gender", "select", None, False, ["Male", "Female", "M", "F"]),
            ("Marital_Status", "Marital Status", "select", None, False, ["Single", "Married", "Divorced"]),
            ("City_Tier", "City Tier", "number", "e.g., 1, 2, or 3", False, None),
            ("Tenure", "Tenure (Months)", "number", "e.g., 12", False, None),
            ("Account_user_count", "Account User Count", "number", "e.g., 3", False, None),
        ]),
        ("2. Account & Spending", [
            ("account_segment", "Account Segment", "select", None, False, [
                "Regular", "Regular +", "Regular Plus", "Super", "Super +", "Super Plus", "HNI"
            ]),
            ("Payment", "Payment Method", "select", None, False, [
                "Debit Card", "Credit Card", "UPI", "E wallet", "Cash on Delivery"
            ]),
            ("Login_device", "Login Device", "select", None, False, ["Mobile", "Computer", "&&&&"]),
            ("rev_per_month", "Revenue Per Month", "number", "e.g., 150.5", False, None),
            ("rev_growth_yoy", "YoY Revenue Growth", "number", "e.g., 14", False, None),
            ("cashback", "Cashback Amount", "number", "e.g., 120.0", False, None),
            ("coupon_used_for_payment", "Coupons Used", "number", "e.g., 2", False, None),
        ]),
        ("3. Support & Satisfaction", [
            ("Service_Score", "Service Score", "number", "e.g., 3", False, None),
            ("CC_Agent_Score", "CC Agent Score", "number", "e.g., 4", False, None),
            ("CC_Contacted_LY", "CC Contacted Last Year", "number", "e.g., 2", False, None),
            ("Day_Since_CC_connect", "Days Since CC Connect", "number", "e.g., 5", False, None),
            ("Complain_ly", "Complained Last Year (0 or 1)", "select", None, False, ["0", "1"]),
        ])
    ]

    parts = [
        f'{LT}!DOCTYPE html>{LT}html lang="en">{LT}head>{LT}meta charset="UTF-8">',
        f'{LT}meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f'{LT}title>Customer Churn Prediction{LT}/title>',
        f'{LT}script src="https://tailwindcss.com">{LT}/script>{LT}/head>',
        f'{LT}body class="bg-slate-100 min-h-screen py-8 px-4 font-sans">',
        f'{LT}div class="max-w-4xl mx-auto bg-white rounded-2xl shadow-lg overflow-hidden border border-slate-200">',
        f'{LT}div class="bg-indigo-600 px-8 py-6 text-white flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">',
        f'{LT}div>{LT}h1 class="text-2xl font-bold">Customer Churn Prediction{LT}/h1>',
        f'{LT}p class="text-indigo-100 text-sm mt-1">Only Account ID is required; blank fields are automatically imputed.{LT}/p>{LT}/div>',
        f'{LT}div class="flex gap-2">',
        f'{LT}button type="button" id="sampleBtn" class="bg-indigo-500 hover:bg-indigo-400 text-white text-xs font-semibold px-3 py-2 rounded-lg border border-indigo-400">Fill Sample Data{LT}/button>',
        f'{LT}a href="/docs" target="_blank" class="bg-white/10 hover:bg-white/20 text-white text-xs font-semibold px-3 py-2 rounded-lg">API Docs{LT}/a>',
        f'{LT}/div>{LT}/div>',
        f'{LT}form id="churnForm" class="p-8 space-y-8">'
    ]

    for title, fields in sections:
        parts.append(f'{LT}div>{LT}h2 class="text-base font-bold text-slate-800 border-b border-slate-200 pb-2 mb-4">{title}{LT}/h2>')
        parts.append(f'{LT}div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">')
        for fid, label, ftype, placeholder, req, opts in fields:
            req_attr = "required" if req else ""
            parts.append(f'{LT}div>{LT}label class="block text-xs font-semibold text-slate-600 uppercase mb-1">{label}{LT}/label>')
            if ftype == "select":
                parts.append(f'{LT}select id="{fid}" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-indigo-500 focus:outline-none">')
                parts.append(f'{LT}option value="">-- Optional --{LT}/option>')
                for opt in opts:
                    parts.append(f'{LT}option value="{opt}">{opt}{LT}/option>')
                parts.append(f'{LT}/select>')
            else:
                step = "1" if fid == "AccountID" else "any"
                parts.append(f'{LT}input type="number" step="{step}" id="{fid}" {req_attr} placeholder="{placeholder}" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none">')
            parts.append(f'{LT}/div>')
        parts.append(f'{LT}/div>{LT}/div>')

    parts.extend([
        f'{LT}div class="flex flex-col sm:flex-row gap-3 pt-4 border-t border-slate-200">',
        f'{LT}button type="submit" id="submitBtn" class="flex-1 bg-indigo-600 hover:bg-indigo-700 text-white font-semibold py-3 px-6 rounded-xl shadow-sm">Predict Customer Churn{LT}/button>',
        f'{LT}button type="reset" id="resetBtn" class="bg-slate-100 hover:bg-slate-200 text-slate-700 font-semibold py-3 px-6 rounded-xl">Clear Form{LT}/button>',
        f'{LT}/div>{LT}/form>',
        f'{LT}div id="resultBox" class="hidden mx-8 mb-8 p-6 rounded-xl border-2">',
        f'{LT}div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">',
        f'{LT}div>{LT}p id="resultAccount" class="text-xs font-bold uppercase tracking-wider opacity-75">{LT}/p>',
        f'{LT}h3 id="resultLabel" class="text-2xl font-extrabold mt-1">{LT}/h3>{LT}/div>',
        f'{LT}div class="sm:text-right">{LT}p class="text-xs font-bold uppercase tracking-wider opacity-75">Churn Probability{LT}/p>',
