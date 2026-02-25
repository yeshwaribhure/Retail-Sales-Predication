
# 📊 Retail Sales Prediction System

A Machine Learning based Retail Sales Forecasting System developed as a Final Year B.Tech Project.  
The system predicts future and past sales using multiple forecasting models and provides a Streamlit-based interactive dashboard for visualization and comparison.

---

## 🚀 Project Overview

This project focuses on forecasting retail sales using historical data, trends, and time-series analysis techniques. Multiple machine learning and deep learning models are implemented and compared to determine the best-performing approach.

The system allows users to:
- Select any date range
- Generate predictions
- Compare multiple models
- Visualize results graphically

---

## 🧠 Models Implemented

- 📈 ARIMA (AutoRegressive Integrated Moving Average)
- 🔁 LSTM (Long Short-Term Memory)
- 🧩 CNN (Convolutional Neural Network)
- 🌲 Random Forest (Initial Model)
- 📉 Linear Regression (Baseline Model)

---

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Statsmodels
- TensorFlow / Keras
- Streamlit

---

## 📂 Project Structure
Retail-Sales-Forecasting/
│
├── data/
│ ├── raw/
│ ├── train_test_split/
│
├── models/
│ ├── arima.pkl
│ ├── lstm.pkl
│ ├── cnn.pkl
│
├── scripts/
│ ├── train_arima.py
│ ├── train_lstm.py
│ ├── train_cnn.py
│
├── app.py
├── requirements.txt
└── README.md

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
git clone <your-repo-link>
cd Retail-Sales-Forecasting

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install Dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

If requirements.txt is not available:
pip install pandas numpy matplotlib scikit-learn statsmodels tensorflow streamlit

▶️ Running the Application
To launch the Streamlit dashboard:

python -m streamlit run app.py

📊 Features
-Historical sales analysis
-Time-series forecasting
-Multi-model comparison
-Graphical visualization of predictions
-Custom date range selection
-Model performance evaluation (MAE, RMSE, etc.)

📈 Output
-Numerical prediction results
-Graph comparison of ARIMA, LSTM, and CNN
-Forecast trends visualization
-Model accuracy comparison

🎓 Academic Information
-Final Year B.Tech Project
-Domain: Machine Learning & Time Series Forecasting
-Focus: Retail Sales Analytics & Prediction

🔮 Future Improvements
-Real-time data integration
-Cloud deployment (AWS / GCP)
-Automated hyperparameter tuning
-Business intelligence dashboard enhancements

📌 Conclusion

This project demonstrates practical implementation of time-series forecasting using classical statistical methods and deep learning approaches, along with full-stack integration using Streamlit for real-time visualization.
