import pandas as pd
import os
from statsmodels.tsa.arima.model import ARIMA
import joblib

# ==== Configuration ====
DATA_PATH = 'C:/Users/Saurabh/Desktop/Retail Sales Predication/data/MRP_data.xls'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'arima_model.pkl')

# ==== Create models directory if it doesn't exist ====
os.makedirs(MODEL_DIR, exist_ok=True)

# ==== Load and preprocess data ====
df = pd.read_excel(DATA_PATH)

# Normalize column names
df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

# Identify date column
date_col = next((col for col in df.columns if 'date' in col or 'time' in col), None)
if date_col is None:
    raise KeyError("❌ Could not find a column related to date or time in the dataset.")

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col)
df.rename(columns={date_col: 'date'}, inplace=True)

# Group by date and sum sales
if 'sales' not in df.columns:
    raise KeyError("❌ The dataset must contain a 'sales' column (case-insensitive).")

daily_sales = df.groupby('date')['sales'].sum()

# ==== Train ARIMA Model ====
model = ARIMA(daily_sales, order=(5, 1, 0))  # You can tune (p,d,q)
fitted_model = model.fit()

# ==== Save ARIMA Model ====
joblib.dump(fitted_model, MODEL_PATH)
print(f"✅ ARIMA model saved at {MODEL_PATH}")
