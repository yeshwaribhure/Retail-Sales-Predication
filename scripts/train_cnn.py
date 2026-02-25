import os
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import timedelta
import joblib
from tensorflow.keras.models import load_model
from statsmodels.tsa.arima.model import ARIMAResults

# ==== Config ====
DATA_PATH = 'data/MRP_data.xls'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'cnn_model.h5')
SCALER_PATH = os.path.join(MODEL_DIR, 'cnn_scaler.save')
WINDOW_SIZE = 30

def compare_models(start_date, end_date):
    # Load sales data
    df = pd.read_excel(DATA_PATH)
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]
    #df['date'] = pd.to_datetime(df['date'])
    #df = df.sort_values('date')
    # Normalize columns
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

    # Dynamically find the date column
    date_col = next((col for col in df.columns if 'date' in col or 'time' in col), None)
    if date_col is None:
        raise KeyError("❌ Could not find a 'date' column in the input data.")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    df.rename(columns={date_col: 'date'}, inplace=True)

    daily_sales = df.groupby('date')['sales'].sum().reset_index()

    # Load models
    scaler = joblib.load(SCALER_PATH)
    cnn_model = load_model(MODEL_PATH, compile=False)
    lstm_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, 'lstm_model.h5'), compile=False)
    arima_model = joblib.load(os.path.join(MODEL_DIR, 'arima_model.pkl'))

    # Prepare data
    scaled_sales = scaler.transform(daily_sales[['sales']])
    seq = list(scaled_sales[-WINDOW_SIZE:])

    current = start_date
    cnn_preds, lstm_preds, arima_preds, dates = [], [], [], []

    while current <= end_date:
        x_input = np.array(seq[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
        cnn_pred = cnn_model.predict(x_input, verbose=0)[0][0]
        lstm_pred = lstm_model.predict(x_input, verbose=0)[0][0]

        seq.append([cnn_pred])

        cnn_preds.append(scaler.inverse_transform([[cnn_pred]])[0][0])
        lstm_preds.append(scaler.inverse_transform([[lstm_pred]])[0][0])
        dates.append(current)
        current += timedelta(days=1)

    arima_forecast = arima_model.forecast(steps=len(dates))

    # Combine into DataFrame
    result = pd.DataFrame({
        'date': dates,
        'cnn_pred': cnn_preds,
        'lstm_pred': lstm_preds,
        'arima_pred': arima_forecast
    })

    return result
