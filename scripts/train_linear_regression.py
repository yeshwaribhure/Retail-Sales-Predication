import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

# ==== Config ====
DATA_PATH = 'data/MRP_data.xls'
MODEL_DIR = 'models'
SCALER_PATH = os.path.join(MODEL_DIR, 'lr_scaler.save')
MODEL_PATH = os.path.join(MODEL_DIR, 'linear_model.pkl')
WINDOW_SIZE = 30

# ==== Create models directory if it doesn't exist ====
os.makedirs(MODEL_DIR, exist_ok=True)

# ==== Load and preprocess data ====
df = pd.read_excel(DATA_PATH)
df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

# Identify date column
date_col = next((col for col in df.columns if 'date' in col or 'time' in col), None)
if date_col is None:
    raise KeyError("❌ Could not find a column related to date or time.")

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col)
df.rename(columns={date_col: 'date'}, inplace=True)

# Ensure sales column exists
if 'sales' not in df.columns:
    raise KeyError("❌ The dataset must contain a 'sales' column.")

daily_sales = df.groupby('date')['sales'].sum().reset_index()

# Normalize sales values
scaler = MinMaxScaler()
scaled_sales = scaler.fit_transform(daily_sales[['sales']])

# Save the scaler
joblib.dump(scaler, SCALER_PATH)

# Create sequences
X, y = [], []
for i in range(WINDOW_SIZE, len(scaled_sales)):
    X.append(scaled_sales[i - WINDOW_SIZE:i].flatten())
    y.append(scaled_sales[i][0])

X = np.array(X)
y = np.array(y)

# ==== Train Linear Regression model ====
lr_model = LinearRegression()
lr_model.fit(X, y)

# Save model
joblib.dump(lr_model, MODEL_PATH)
print(f"✅ Linear Regression model saved at {MODEL_PATH}")
