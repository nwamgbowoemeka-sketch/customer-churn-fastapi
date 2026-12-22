from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, field_validator
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Customer churn prediction using XGBoost",
    version="1.2.0"
)

model = XGBClassifier()
model.load_model(str(BASE_DIR / "xgboost_model.json"))

feature_columns = list(joblib.load(BASE_DIR / "feature_columns_30.joblib"))
scaler = joblib.load(BASE_DIR / "scaler_30.joblib")
num_imputer = joblib.load(BASE_DIR / "numerical_imputer_30.joblib")
cat_imputer = joblib.load(BASE_DIR / "categorical_imputer_30.joblib")

numerical_cols = list(num_imputer.feature_names_in_)
categorical_cols = list(cat_imputer.feature_names_in_)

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


def build_html_ui() -> str:
    S_OPEN = chr(60) + "script"
    S_CLOSE = chr(60) + "/script>"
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

    html = [
        f'<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1.0">'
        f'<title>Customer Churn Prediction</title>'
        f'{S_OPEN} src="https://tailwindcss.com">{S_CLOSE}</head>'
        f'<body class="bg-slate-100 min-h-screen py-8 px-4 font-sans">'
        f'<div class="max-w-4xl mx-auto bg-white rounded-2xl shadow-lg overflow-hidden border border-slate-200">'
        f'<div class="bg-indigo-600 px-8 py-6 text-white flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">'
        f'<div><h1 class="text-2xl font-bold">Customer Churn Prediction</h1>'
        f'<p class="text-indigo-100 text-sm mt-1">Only Account ID is required; blank fields are automatically imputed.</p></div>'
        f'<div class="flex gap-2">'
        f'<button type="button" id="sampleBtn" class="bg-indigo-500 hover:bg-indigo-400 text-white text-xs font-semibold px-3 py-2 rounded-lg border border-indigo-400">Fill Sample Data</button>'
        f'<a href="/docs" target="_blank" class="bg-white/10 hover:bg-white/20 text-white text-xs font-semibold px-3 py-2 rounded-lg">API Docs</a>'
        f'</div></div><form id="churnForm" class="p-8 space-y-8">'
    ]

    for title, fields in sections:
        html.append(f'<div><h2 class="text-base font-bold text-slate-800 border-b border-slate-200 pb-2 mb-4">{title}</h2>')
        html.append('<div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">')
        for fid, label, ftype, placeholder, req, opts in fields:
            req_attr = "required" if req else ""
            html.append(f'<div><label class="block text-xs font-semibold text-slate-600 uppercase mb-1">{label}</label>')
            if ftype == "select":
                opts_html = "".join(f'<option value="{o}">{o}</option>' for o in opts)
                html.append(f'<select id="{fid}" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"><option value="">-- Optional --</option>{opts_html}</select>')
            else:
                step = "1" if fid == "AccountID" else "any"
                html.append(f'<input type="number" step="{step}" id="{fid}" {req_attr} placeholder="{placeholder}" class="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm">')
            html.append('</div>')
        html.append('</div></div>')

    js = (
        'const numFields=["Tenure","City_Tier","CC_Contacted_LY","Service_Score","Account_user_count","CC_Agent_Score","rev_per_month","Complain_ly","rev_growth_yoy","coupon_used_for_payment","Day_Since_CC_connect","cashback"];'
        'const catFields=["Payment","Gender","account_segment","Marital_Status","Login_device"];'
        'document.getElementById("sampleBtn").addEventListener("click",()=>{'
        'const s={AccountID:50001,Gender:"Female",Marital_Status:"Single",City_Tier:3,Tenure:1,Account_user_count:4,account_segment:"Regular Plus",Payment:"Debit Card",Login_device:"Mobile",rev_per_month:125.5,rev_growth_yoy:12,cashback:110,coupon_used_for_payment:1,Service_Score:3,CC_Agent_Score:4,CC_Contacted_LY:3,Day_Since_CC_connect:2,Complain_ly:"1"};'
        'Object.entries(s).forEach(([k,v])=>document.getElementById(k).value=v);});'
        'document.getElementById("resetBtn").addEventListener("click",()=>document.getElementById("resultBox").classList.add("hidden"));'
        'document.getElementById("churnForm").addEventListener("submit",async(e)=>{e.preventDefault();'
        'const btn=document.getElementById("submitBtn"),box=document.getElementById("resultBox");'
        'btn.disabled=true;btn.textContent="Analyzing...";'
        'const payload={AccountID:parseInt(document.getElementById("AccountID").value,10)};'
        'numFields.forEach(f=>{const v=document.getElementById(f).value.trim();payload[f]=v===""?null:parseFloat(v);});'
        'catFields.forEach(f=>{const v=document.getElementById(f).value.trim();payload[f]=v===""?null:v;});'
        'try{const res=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});'
        'const data=await res.json();if(!res.ok)throw new Error(JSON.stringify(data.detail));'
        'box.className="mx-8 mb-8 p-6 rounded-xl border-2 "+(data.churn_prediction===1?"bg-red-50 border-red-300 text-red-900":"bg-emerald-50 border-emerald-300 text-emerald-900");'
        'document.getElementById("resultAccount").textContent="Account ID: "+data.AccountID;'
        'document.getElementById("resultLabel").textContent=data.prediction_label;'
                'document.getElementById("resultProb").textContent=(data.churn_probability*100).toFixed(2)+"%";'
        '}catch(err){alert("Error: "+err.message);}finally{btn.disabled=false;btn.textContent="Predict Customer Churn";}});'
    )

    html.append(
        f'<div class="pt-4 border-t border-slate-200 flex flex-col sm:flex-row gap-3 justify-end">'
        f'<button type="reset" id="resetBtn" class="px-5 py-2.5 rounded-lg border border-slate-300 text-slate-700 font-semibold text-sm hover:bg-slate-50">Clear Form</button>'
        f'<button type="submit" id="submitBtn" class="px-6 py-2.5 rounded-lg bg-indigo-600 text-white font-semibold text-sm hover:bg-indigo-700">Predict Customer Churn</button>'
        f'</div></form>'
        f'<div id="resultBox" class="hidden mx-8 mb-8 p-6 rounded-xl border-2">'
        f'<div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">'
        f'<div><p id="resultAccount" class="text-xs font-bold uppercase tracking-wider opacity-75"></p>'
        f'<h3 id="resultLabel" class="text-2xl font-extrabold mt-1"></h3></div>'
        f'<div class="sm:text-right"><p class="text-xs font-semibold uppercase opacity-75">Churn Probability</p>'
        f'<p id="resultProb" class="text-3xl font-black"></p></div>'
        f'</div></div></div>'
        f'{S_OPEN}>{js}{S_CLOSE}</body></html>'
    )
    return "".join(html)


@app.get("/", response_class=HTMLResponse)
def home():
    return build_html_ui()


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "feature_count": len(feature_columns),
        "prediction_endpoint_ready": True
    }


@app.post("/predict")
def predict(customer: CustomerData):
    try:
        data = pd.DataFrame([customer.model_dump()])

        for col in numerical_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        data[numerical_cols] = num_imputer.transform(data[numerical_cols])
        data[categorical_cols] = cat_imputer.transform(data[categorical_cols])

        for col in categorical_cols:
            data[col] = pd.Categorical(
                data[col],
                categories=TRAINING_CATEGORIES[col]
            )

        encoded = pd.get_dummies(
            data,
            columns=categorical_cols,
            drop_first=True
        )

        encoded = encoded.reindex(
            columns=feature_columns,
            fill_value=0
        ).astype(float)

        scaled = pd.DataFrame(
            scaler.transform(encoded),
            columns=feature_columns
        )

        prediction = int(model.predict(scaled)[0])
        probability = float(model.predict_proba(scaled)[0][1])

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

