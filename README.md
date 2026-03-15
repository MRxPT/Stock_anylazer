# AI Stock Price Prediction System

This is a production-ready, modular Artificial Intelligence system designed to fetch historical stock data, generate technical indicators, train a Deep Learning (LSTM) neural network, and provide comprehensive dashboard analysis for predictive stock trading.

## 🚀 Features
- **Automated Data Pipeline**: Fetches market data from Yahoo Finance.
- **Advanced Feature Engineering**: Computes Moving Averages (MA50, MA200), RSI, Daily Returns, and Volatility.
- **Deep Learning Model**: Utilizes a multi-layer Long Short-Term Memory (LSTM) network built with TensorFlow/Keras to predict continuous future prices.
- **Interactive UI**: A sleek, real-time Streamlit dashboard that provides trading heuristics (Buy/Sell/Hold) alongside interactive Plotly candlestick charting.

---

## 💻 Installation & Setup

Ensure you have Python 3.9+ installed and a virtual environment activated.

1. **Clone or Navigate to the Repository**
2. **Install Dependencies**
   Run the following command from the root of the project to install all required libraries:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🧠 System Usage Instructions

The project is broken into a modular backend and an interactive frontend. 

### 1. Retraining the Neural Network Model
If you want to train the model on a different stock ticker (e.g., MSFT or GOOG), or refresh the model with the latest years of data, you must run the training script.

From the project root directory, run:
```bash
python src/models/train_model.py
```
*Note: By default, `train_model.py` is configured to train a model for `AAPL` for 10 epochs. To train for a different stock, modify the `train(ticker="MSFT", ...)` arguments at the bottom of the `train_model.py` file.*

Running this script will:
1. Download fresh raw data to `data/raw/`
2. Train the LSTM model and save it locally to `models/{ticker}_lstm_model.keras`
3. Generate and save training loss visualization images in the `models/` directory

### 2. Evaluating the Model
You can dynamically test the model's physical accuracy (RMSE, MAE, R²) and generate residual error and prediction charts by running:
```bash
python src/models/evaluate_model.py
```

### 3. Launching the Streamlit Dashboard
To launch the interactive frontend for live prediction analysis, run the following command from the project root:

```bash
streamlit run dashboard/app.py
```

This will spin up a local server (typically at `http://localhost:8501`). On the dashboard, you can:
- Enter your targeted stock ticker (ensure you have trained a model for it first!).
- Expand the historical tracking window.
- View real-time technical charting mapped directly alongside the AI's predicted heuristics.

---

## 📁 Project Architecture
```text
stockmrkt/
├── config/                  # Configuration items
├── dashboard/               # Streamlit app
│   └── app.py
├── data/                    # Local DB for raw & processed sets
│   └── raw/
├── models/                  # Saved .keras models & plot images
├── notebooks/               # Jupyter/colab exploratory analysis
├── src/                     # Source Code
│   ├── data/
│   │   ├── data_loader.py
│   │   ├── feature_engineering.py
│   │   └── preprocessing.py
│   └── models/
│       ├── evaluate_model.py
│       ├── model.py
│       ├── predict.py
│       └── train_model.py
├── requirements.txt         # Dependency tree
└── README.md                # Documentation
```
