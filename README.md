\# Customer Churn Prediction API



A machine learning API for predicting customer churn using

XGBoost and FastAPI.



\## Project Overview



This project uses a trained XGBoost classification model

to predict whether a customer is likely to churn.



The model accepts 18 customer input features and uses

30 preprocessed features for prediction.



\## Technologies



\- Python

\- FastAPI

\- XGBoost

\- Scikit-learn

\- Pandas

\- NumPy

\- Joblib

\- Uvicorn



\## Project Structure



backend\_files/

├── main.py

├── xgboost\_model.json

├── feature\_columns\_30.joblib

├── scaler\_30.joblib

├── numerical\_imputer\_30.joblib

├── categorical\_imputer\_30.joblib

├── requirements.txt

├── .gitignore

└── README.md



\## Installation



Install dependencies:



pip install -r requirements.txt



\## Run the Application



Start the FastAPI server:



python -m uvicorn main:app --reload



\## API Documentation



Open:



http://127.0.0.1:8000/docs



\## API Endpoints



GET /



Checks whether the application is running.



GET /health



Returns the model loading and health status.



POST /predict



Accepts customer information and returns:



\- Customer ID

\- Churn prediction

\- Churn probability

\- Prediction label



\## Model Information



Algorithm: XGBoost Classifier



Original input features: 18



Model features after preprocessing: 30



Numerical imputation: Median



Categorical imputation: Most frequent



Categorical encoding: One-hot encoding



Feature scaling: StandardScaler



\## Deployment Status



The application has been tested successfully using

FastAPI Swagger UI on a local Windows computer.



Cloud deployment is pending.

