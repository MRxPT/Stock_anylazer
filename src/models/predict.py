"""
Prediction Engine Module for AI Stock Price Prediction System.
This module loads the trained LSTM model, fetches the latest stock data,
predicts the next day's closing price, and determines the market trend.
"""

import os
import logging
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

from src.data.data_loader import fetch_stock_data
from src.data.preprocessing import handle_missing_values, normalize_data

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

def get_latest_data(ticker: str, seq_length: int = 60) -> pd.DataFrame:
    """
    Fetches the necessary recent data to form the input sequence for prediction.
    We need at least `seq_length` days of data. We fetch a bit more (e.g., 1 year)
    to ensure we have enough trading days.
    """
    logger.info(f"Fetching latest data for {ticker} to prepare for prediction...")
    # Fetching 1 year is usually enough to guarantee seq_length trading days
    data = fetch_stock_data(ticker=ticker, years=1, output_dir=DATA_DIR)
    
    if data is None or data.empty:
        raise ValueError(f"Could not fetch recent data for {ticker}.")
        
    # Handle missing values
    data = handle_missing_values(data)
    
    if len(data) < seq_length:
        raise ValueError(f"Not enough data to form a sequence. Required: {seq_length}, Got: {len(data)}")
        
    return data

def predict_next_day(
    ticker: str, 
    model_path: str = None, 
    seq_length: int = 60
) -> dict:
    """
    Predicts the next day's closing price for the given ticker.
    
    Args:
        ticker (str): The stock ticker symbol.
        model_path (str): Optional. Path to the saved .keras model. If None, it uses the default path.
        seq_length (int): The sequence length the model was trained on. Default is 60.
        
    Returns:
        dict: A dictionary containing the Predicted Price, Trend Direction, and Confidence Score.
    """
    if model_path is None:
        model_path = os.path.join(MODELS_DIR, f"{ticker}_model.h5")
        
    if not os.path.exists(model_path):
        logger.error(f"Trained model for {ticker} not found at {model_path}.")
        raise FileNotFoundError(f"Model not found: {model_path}")
        
    # 1. Load the trained model
    logger.info(f"Loading trained LSTM model from {model_path}...")
    model = load_model(model_path)
    
    # 2. Fetch the latest data
    df = get_latest_data(ticker, seq_length)
    
    # Get the last `seq_length` days of 'Close' prices
    recent_data = df[['Close']].tail(seq_length)
    last_actual_price = recent_data['Close'].iloc[-1]
    logger.info(f"Last recorded actual close price for {ticker}: ${last_actual_price:.2f}")
    
    # 3. Preprocess the input sequence
    # Note: For accurate predictions, the same Scaler object fitted during training 
    # should ideally be saved and loaded here. For simplicity in this standalone module, 
    # we initialize a new one on recent data, which is an approximation. 
    # In a fully integrated system, load the saved `scaler.pkl`.
    normalized_df, scaler = normalize_data(recent_data, ['Close'])
    
    # Extract the array and reshape for LSTM: (1, seq_length, 1)
    input_sequence = normalized_df['Close'].values
    input_sequence = np.reshape(input_sequence, (1, seq_length, 1))
    
    # 4. Predict the next day price
    logger.info("Executing model prediction...")
    raw_prediction = model.predict(input_sequence)
    
    # Inverse transform to get actual price
    predicted_price = scaler.inverse_transform(raw_prediction)[0][0]
    
    # 5. Determine Trend Direction
    trend = "Bullish" if predicted_price > last_actual_price else "Bearish"
    
    # 6. Calculate a conceptual Confidence Score
    # For neural networks predicting continuous regression values without probabilistic outputs,
    # true confidence intervals require techniques like Monte Carlo Dropout.
    # Here, we create a proxy heuristic based on the magnitude of the predicted daily change.
    percentage_change = abs((predicted_price - last_actual_price) / last_actual_price) * 100
    
    # We assign higher confidence to moderate, realistic daily changes, 
    # and lower confidence if the model predicts an absurdly huge spike or drop.
    # Base confidence is ~85%. Decreases as the predicted price swings wildly (>10% daily).
    base_confidence = 85.0
    confidence_penalty = percentage_change * 2.5 
    confidence_score = max(50.0, min(99.9, base_confidence - confidence_penalty))
    
    result = {
        "Ticker": ticker,
        "Last_Actual_Price": round(float(last_actual_price), 2),
        "Predicted_Price": round(float(predicted_price), 2),
        "Predicted_Change_Pct": round(float(percentage_change), 2),
        "Trend_Direction": trend,
        "Confidence_Score_Pct": round(float(confidence_score), 2)
    }
    
    logger.info(f"--- Prediction Results for {ticker} ---")
    logger.info(f"Predicted Price: ${result['Predicted_Price']} ({trend})")
    logger.info(f"Confidence Score: {result['Confidence_Score_Pct']}%")
    
    return result

if __name__ == "__main__":
    # Example standalone execution
    try:
        results = predict_next_day(ticker="AAPL")
        print("\n--- Final Output ---")
        for key, value in results.items():
            print(f"{key}: {value}")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
