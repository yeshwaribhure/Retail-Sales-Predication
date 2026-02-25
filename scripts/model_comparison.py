import pandas as pd
import numpy as np
import os
from datetime import timedelta, datetime
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from statsmodels.tsa.arima.model import ARIMAResults

# ==== Configuration ====
DATA_PATH = 'C:/Users/Saurabh/Desktop/Retail Sales Predication/data/MRP_data.xls'
MODEL_DIR = 'models'
SCALER_PATH = os.path.join(MODEL_DIR, 'cnn_scaler.save')
CNN_PATH = os.path.join(MODEL_DIR, 'cnn_model.h5')
LSTM_PATH = os.path.join(MODEL_DIR, 'lstm_model.h5')
ARIMA_PATH = os.path.join(MODEL_DIR, 'arima_model.pkl')
WINDOW_SIZE = 30

def load_data():
    df = pd.read_excel(DATA_PATH, engine='xlrd')
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]
    date_col = next((col for col in df.columns if 'date' in col or 'time' in col), None)
    if date_col is None:
        raise KeyError("Date column not found.")
    df[date_col] = pd.to_datetime(df[date_col])
    df.rename(columns={date_col: 'date'}, inplace=True)
    df = df.sort_values('date')
    if 'sales' not in df.columns:
        raise KeyError("Sales column not found.")
    daily_sales = df.groupby('date')['sales'].sum().reset_index()
    return daily_sales

def predict_with_cnn(data, scaler, model, start_date, end_date):
    scaled = scaler.transform(data[['sales']])
    data_seq = list(scaled[-WINDOW_SIZE:])

    results = []
    current_date = start_date

    while current_date <= end_date:
        x_input = np.array(data_seq[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
        pred = model.predict(x_input, verbose=0)
        results.append((current_date, scaler.inverse_transform(pred)[0][0]))
        data_seq.append(pred[0])
        current_date += timedelta(days=1)

    return pd.DataFrame(results, columns=['date', 'cnn_pred'])

def predict_with_lstm(data, scaler, model, start_date, end_date):
    scaled = scaler.transform(data[['sales']])
    data_seq = list(scaled[-WINDOW_SIZE:])

    results = []
    current_date = start_date

    while current_date <= end_date:
        x_input = np.array(data_seq[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
        pred = model.predict(x_input, verbose=0)
        results.append((current_date, scaler.inverse_transform(pred)[0][0]))
        data_seq.append(pred[0])
        current_date += timedelta(days=1)

    return pd.DataFrame(results, columns=['date', 'lstm_pred'])

def predict_with_arima(model, last_date, days):
    if days <= 0:
        raise ValueError("ARIMA cannot predict for a past date range.")
    forecast = model.forecast(steps=days)
    dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]
    return pd.DataFrame({'date': dates, 'arima_pred': forecast.values})

def compare_models(start_date, end_date):
    data = load_data()
    scaler = joblib.load(SCALER_PATH)

    cnn_model = tf.keras.models.load_model(CNN_PATH, compile=False)
    cnn_model.compile(optimizer='adam', loss='mse', metrics=[tf.keras.metrics.MeanSquaredError()])

    lstm_model = tf.keras.models.load_model(LSTM_PATH, compile=False)
    lstm_model.compile(optimizer='adam', loss='mse', metrics=[tf.keras.metrics.MeanSquaredError()])

    arima_model = joblib.load(ARIMA_PATH)

    cnn_df = predict_with_cnn(data, scaler, cnn_model, start_date, end_date)
    lstm_df = predict_with_lstm(data, scaler, lstm_model, start_date, end_date)

    max_data_date = data['date'].max().date()
    days = (end_date - max_data_date).days

    if days > 0:
        arima_df = predict_with_arima(arima_model, max_data_date, days)
        df = pd.merge(cnn_df, lstm_df, on='date')
        df = pd.merge(df, arima_df, on='date')
    else:
        df = pd.merge(cnn_df, lstm_df, on='date')

    return df

def plot_predictions(df):
    plt.figure(figsize=(12,6))
    plt.plot(df['date'], df['cnn_pred'], label='CNN')
    plt.plot(df['date'], df['lstm_pred'], label='LSTM')
    if 'arima_pred' in df.columns:
        plt.plot(df['date'], df['arima_pred'], label='ARIMA')
    plt.xlabel('Date')
    plt.ylabel('Predicted Sales')
    plt.title('Model Predictions Comparison')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Make compare_models importable
__all__ = ['compare_models']
