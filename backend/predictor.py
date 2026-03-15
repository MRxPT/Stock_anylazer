import os
import sys
import logging

import pandas as pd
import numpy as np

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add the project root to the python path so imports work correctly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.data.data_loader import fetch_stock_data
from src.data.feature_engineering import generate_features
from src.models.predict import predict_next_day

# Constants
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

def get_recommendation(trend: str, confidence: float, rsi: float = None) -> str:
    """
    Generates a Buy/Hold/Sell recommendation based on prediction and RSI constraints.
    """
    if rsi is not None:
        if trend == "Bullish" and confidence > 70.0 and rsi < 70.0:
            return "BUY"
        elif trend == "Bearish" and confidence > 70.0 and rsi > 30.0:
            return "SELL"
    else:
        if trend == "Bullish" and confidence > 75.0:
            return "BUY"
        elif trend == "Bearish" and confidence > 75.0:
            return "SELL"
    
    return "HOLD"

def run_prediction(ticker: str, days_history: int = 730) -> dict:
    """
    Runs the entire prediction pipeline for a given ticker and returns the UI-ready data.
    """
    ticker = ticker.upper().strip()
    model_path = os.path.join(MODELS_DIR, f"{ticker}_model.h5")
    
    if not os.path.exists(model_path):
        return {"error": f"Trained model not found for '{ticker}'. Please train a model via `src.models.train` first."}
    
    years_to_fetch = max(1, days_history // 365 + 1)
    raw_data = fetch_stock_data(ticker=ticker, years=years_to_fetch, output_dir=DATA_DIR)
    
    if raw_data is None or raw_data.empty:
        return {"error": f"Failed to retrieve stock data for {ticker}. Ensure ticker is valid."}

    raw_data = raw_data.tail(days_history)
    
    try:
        tech_data = generate_features(raw_data)
        
        latest_close = float(tech_data['Close'].iloc[-1])
        latest_rsi = float(tech_data['RSI'].iloc[-1]) if 'RSI' in tech_data.columns else None
        
        prediction_results = predict_next_day(ticker=ticker, model_path=model_path)
        
        predicted_price = float(prediction_results['Predicted_Price'])
        trend_dir = prediction_results['Trend_Direction']
        confidence_pct = float(prediction_results['Confidence_Score_Pct'])
        pct_change = float(prediction_results['Predicted_Change_Pct'])
        
        recommendation = get_recommendation(trend_dir, confidence_pct, latest_rsi)
        
        # Prepare graph data (last 30 days for plotting)
        plot_data = tech_data.tail(30).copy()
        history = []
        for idx, row in plot_data.iterrows():
            history.append({
                "date": str(idx.date()) if hasattr(idx, 'date') else str(idx),
                "open": float(row.get('Open', 0)),
                "high": float(row.get('High', 0)),
                "low": float(row.get('Low', 0)),
                "close": float(row.get('Close', 0)),
                "rsi": float(row.get('RSI', 0)) if not pd.isna(row.get('RSI')) else None,
                "ma50": float(row.get('MA50', 0)) if not pd.isna(row.get('MA50')) else None,
                "ma200": float(row.get('MA200', 0)) if not pd.isna(row.get('MA200')) else None
            })
            
        return {
            "success": True,
            "ticker": ticker,
            "latest_close": latest_close,
            "predicted_price": predicted_price,
            "trend": trend_dir,
            "confidence": confidence_pct,
            "pct_change": pct_change,
            "recommendation": recommendation,
            "latest_rsi": latest_rsi,
            "history": history
        }
        
    except Exception as e:
        logger.error(f"Prediction error for {ticker}: {str(e)}")
        return {"error": f"Error during prediction: {str(e)}"}
