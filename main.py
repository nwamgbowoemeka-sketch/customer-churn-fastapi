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
# 6. USER INTERFACE HTML TEMPLATE
# =====================================================

HTML_INTERFACE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Churn Prediction</title>
    <script src="https://tailwindcss.com"></script>
</head>
<body class="bg-slate-100 min-h-screen py-8 px-4 font-sans">
    <div class="max-w-4xl mx-auto bg-white rounded-2xl shadow-lg overflow-hidden border border-slate-200">
        
        <!-- Header -->
        <div class="bg-indigo-600 px-8 py-6 text-white flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
            <div>
                <h1 class="text-2xl font-bold tracking-tight">Customer Churn Prediction</h1>
                <p class="text-indigo-100 text-sm mt-1">
                    Enter customer details below. Only <strong>Account ID</strong> is required; blank fields are automatically imputed.
                </p>
            </div>
            <div class="flex gap-2">
                <button type="button" id="sampleBtn" class="bg-indigo-500 hover:bg-indigo-400 text-white text-xs font-semibold px-3 py-2 rounded-lg border border-indigo-400 transition">
                    Fill Sample Data
                </button>
                <a href="/docs" target="_blank" class="bg-white/10 hover:bg-white/20 text-white text-xs font-semibold px-3 py-2 rounded-lg transition">
                    API Docs
                </a>
            </div>
        </div>

        <!-- Form -->
        <form id="churnForm" class="p-8 space-y-8">
            
            <!-- Section 1: Customer Profile -->
            <div>
                <h2 class="text-base font-bold text-slate-800 border-b border-slate-200 pb-2 mb-4">1. Customer Profile</h2>
                <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Account ID *</label>
                        <input type="number" id="AccountID" required placeholder="e.g., 50001"
                            class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none">
                    </div>

                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Gender</label>
                        <select id="Gender" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-indigo-500 focus:outline-none">
                            <option value="">-- Optional --</option>
                            <option value="Male">Male</option>
                            <option value="Female">Female</option>
                            <option value="M">M</option>
                            <option value="F">F</option>
                        </select>
                    </div>

                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Marital Status</label>
                        <select id="Marital_Status" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:border-indigo-500 focus:outline-none">
                            <option value="">-- Optional --</option>
                            <option value="Single">Single</option>
                            <option value="Married">Married</option>
                            <option value="Divorced">Divorced</option>
                        </select>
                    </div>

                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">City Tier</label>
                        <input type="number" step="any" id="City_Tier" placeholder="e.g., 1, 2, or 3"
                            class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none">
                    </div>

                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Tenure (Months)</label>
                        <input type="number" step="any" id="Tenure" placeholder="e.g., 12"
                            class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none">
                    </div>

                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Account User Count</label>
                        <input type="number" step="any" id="Account_user_count" placeholder="e.g., 3"
                            class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none">
                    </div>
                </div>
            </div>

            <!-- Section 2: Account & Spending -->
            <div>
                <h2 class="text-base font-bold text-slate-800 border-b border-slate-200 pb-2 mb-4">2. Account & Spending</h2>
                <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                    <div>
                        <label class="block text-xs font-semibold text-slate-600 uppercase mb-1">Account Segment</label>
