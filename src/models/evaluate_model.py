"""
Model Evaluation Module for AI Stock Price Prediction System.
This module evaluates the trained LSTM model dynamically computing
RMSE, MAE, and R² scores, and generating analysis graphs.
"""

import os
import logging
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Computes regression evaluation metrics: RMSE, MAE, R² Score.
    
    Args:
        y_true (np.ndarray): The actual ground-truth values.
        y_pred (np.ndarray): The model's predicted values.
        
    Returns:
        dict: A dictionary containing the computed metrics.
    """
    logger.info("Calculating evaluation metrics...")
    
    # 1. Root Mean Squared Error (RMSE)
    # RMSE measures the average magnitude of the errors by taking the square root 
    # of the average squared differences between prediction and actual observation.
    # It strongly penalizes large errors.
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 2. Mean Absolute Error (MAE)
    # MAE measures the average magnitude of errors in a set of predictions, 
    # without considering their direction. It is less sensitive to outliers than RMSE.
    mae = mean_absolute_error(y_true, y_pred)
    
    # 3. R-squared (R²) Score
    # Represents the proportion of variance for the dependent variable that's explained 
    # by the independent variables in the regression model. (Best possible score is 1.0)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2_Score': r2
    }
    
    logger.info(f"Evaluation Results -> RMSE: {rmse:.4f} | MAE: {mae:.4f} | R²: {r2:.4f}")
    
    return metrics

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, ticker: str, save_path: str):
    """
    Plots a line graph comparing the true stock prices against the predicted prices.
    
    Args:
        y_true (np.ndarray): Actual stock prices.
        y_pred (np.ndarray): Predicted stock prices.
        ticker (str): The stock ticker symbol.
        save_path (str): File path where the plot image will be saved.
    """
    logger.info("Generating predictions vs actual prices plot...")
    plt.figure(figsize=(14, 7))
    
    # Plotting True vs Predicted values
    plt.plot(y_true, color='black', label=f'Actual {ticker} Stock Price')
    plt.plot(y_pred, color='green', label=f'Predicted {ticker} Stock Price')
    
    plt.title(f'{ticker} Stock Price Prediction Analysis')
    plt.xlabel('Time Steps (Days)')
    plt.ylabel(f'{ticker} Stock Price ($)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(save_path)
    logger.info(f"Predictions chart saved to: {save_path}")
    plt.close()

def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, ticker: str, save_path: str):
    """
    Plots a histogram visualizing the distribution of the prediction errors (residuals).
    
    Args:
        y_true (np.ndarray): Actual stock prices.
        y_pred (np.ndarray): Predicted stock prices.
        ticker (str): The stock ticker symbol.
        save_path (str): File path where the plot image will be saved.
    """
    logger.info("Generating error distribution plot...")
    
    # Calculate the residuals (errors)
    errors = y_true - y_pred
    
    plt.figure(figsize=(10, 6))
    
    # Plot histogram of the errors
    plt.hist(errors, bins=50, color='purple', edgecolor='black', alpha=0.7)
    
    plt.title(f'{ticker} Prediction Error Distribution (Residuals)')
    plt.xlabel('Prediction Error ($)')
    plt.ylabel('Frequency')
    plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(save_path)
    logger.info(f"Error distribution chart saved to: {save_path}")
    plt.close()

def evaluate(model, X_test: np.ndarray, y_test: np.ndarray, scaler, ticker: str = "AAPL"):
    """
    Main evaluation pipeline: Reverses scaling, computes metrics, and generates plots.
    
    Args:
        model: The trained Keras model.
        X_test (np.ndarray): The test input physical data features.
        y_test (np.ndarray): The test true values (scaled).
        scaler: The fitted MinMaxScaler used during preprocessing.
        ticker (str): The stock ticker symbol.
    """
    logger.info(f"Starting evaluation pipeline for {ticker}...")
    
    # Ensure output directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # 1. Make predictions using the test dataset
    raw_predictions = model.predict(X_test)
    
    # 2. Inverse map the predictions and true values back to original price scale
    # This is crucial because MSE/MAE on scaled values (0-1) are meaningless 
    # to stakeholders looking for actual dollar ($) variances.
    
    # If the scaler scaled a (samples, 1) array, ensure we pass the correct shape
    y_pred_unscaled = scaler.inverse_transform(raw_predictions)
    
    # y_test might be 1D, reshape to (samples, 1) for inverse_transform
    y_test_reshaped = y_test.reshape(-1, 1)
    y_true_unscaled = scaler.inverse_transform(y_test_reshaped)
    
    # 3. Calculate evaluation metrics
    metrics = calculate_metrics(y_true_unscaled, y_pred_unscaled)
    
    # 4. Generate & Save Plots
    pred_plot_path = os.path.join(MODELS_DIR, f"{ticker}_predictions_vs_actual.png")
    plot_predictions(y_true_unscaled, y_pred_unscaled, ticker, pred_plot_path)
    
    err_plot_path = os.path.join(MODELS_DIR, f"{ticker}_error_distribution.png")
    plot_error_distribution(y_true_unscaled, y_pred_unscaled, ticker, err_plot_path)
    
    logger.info("Evaluation pipeline completed successfully.")
    return metrics

if __name__ == "__main__":
    logger.info("Running evaluation module in standalone mode.")
    logger.info("To test end-to-end, call evaluate(model, X_test, y_test, scaler).")
