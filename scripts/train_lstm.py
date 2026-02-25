import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import joblib

# ==== Configuration ====
DATA_PATH = 'C:/Users/Saurabh/Desktop/Retail Sales Predication/data/MRP_data.xls'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'lstm_model.h5')
SCALER_PATH = os.path.join(MODEL_DIR, 'lstm_scaler.save')
WINDOW_SIZE = 30
EPOCHS = 50
BATCH_SIZE = 32

# ==== Create models directory if it doesn't exist ====
os.makedirs(MODEL_DIR, exist_ok=True)

# ==== Load and preprocess data ====
df = pd.read_excel(DATA_PATH)

# Normalize column names
df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

# Identify the date column
date_col = next((col for col in df.columns if 'date' in col or 'time' in col), None)
if date_col is None:
    raise KeyError("❌ Could not find a column related to date or time in the dataset.")

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col)
df.rename(columns={date_col: 'date'}, inplace=True)

# Group by date to get daily sales
if 'sales' not in df.columns:
    raise KeyError("❌ The dataset must contain a 'sales' column (case-insensitive).")

daily_sales = df.groupby('date')['sales'].sum().reset_index()

# Normalize sales
scaler = MinMaxScaler()
scaled_sales = scaler.fit_transform(daily_sales[['sales']].values)

# Save the scaler
joblib.dump(scaler, SCALER_PATH)

# Create LSTM sequences
X, y = [], []
for i in range(WINDOW_SIZE, len(scaled_sales)):
    X.append(scaled_sales[i - WINDOW_SIZE:i])
    y.append(scaled_sales[i])

X, y = np.array(X), np.array(y)
X = X.reshape((X.shape[0], X.shape[1], 1))  # LSTM input shape

# ==== Build LSTM Model ====
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(WINDOW_SIZE, 1)))
model.add(Dropout(0.2))
model.add(LSTM(32))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')
model.summary()

# ==== Train Model ====
model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

# ==== Save Model ====
model.save(MODEL_PATH)
print(f"✅ LSTM model saved at {MODEL_PATH}")
