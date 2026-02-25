import streamlit as st
from datetime import date, timedelta
import pandas as pd
from scripts.train_cnn import compare_models

# === Streamlit Page Config ===
st.set_page_config(page_title="Retail Sales Forecasting", layout="wide")

st.title("📈 Retail Sales Forecasting Dashboard")
st.markdown("Compare CNN, LSTM, and ARIMA model predictions for your selected date range.")

# === Date Range Input ===
col1, col2 = st.columns(2)
with col1:
    start_date = st.date_input("Select Start Date", value=date.today() + timedelta(days=1))
with col2:
    end_date = st.date_input("Select End Date", value=start_date + timedelta(days=7))

if start_date > end_date:
    st.error("❌ Start date cannot be after end date.")
else:
    # === Trigger Forecasting ===
    if st.button("Run Forecast"):
        with st.spinner("Generating predictions..."):
            try:
                df = compare_models(start_date, end_date)
                st.success("✅ Forecast generated successfully!")

                # === Display DataFrame ===
                st.subheader("📋 Predicted Sales Data")
                st.dataframe(df.style.format({'cnn_pred': '{:.2f}', 'lstm_pred': '{:.2f}', 'arima_pred': '{:.2f}' if 'arima_pred' in df.columns else ''}))

                # === Line Chart ===
                st.subheader("📊 Model Predictions Comparison")
                chart_data = df.set_index("date")
                st.line_chart(chart_data)

            except Exception as e:
                st.error(f"❌ Error: {e}")
