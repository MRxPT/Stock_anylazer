"""
Data Preprocessing Module for AI Stock Price Prediction System.
This module is responsible for loading raw stock data, handling missing values,
normalizing the data, and preparing sequences for LSTM model training.
"""

import os
import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    Loads raw stock data from a CSV file.

    Args:
        file_path (str): The absolute or relative path to the CSV file.

    Returns:
        pd.DataFrame or None: Loaded dataframe or None if loading fails.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return None

    try:
        data = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        logger.info(f"Successfully loaded data from {file_path}. Shape: {data.shape}")
        return data
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        return None

def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values in the dataset using forward fill, then backward fill.

    Args:
        data (pd.DataFrame): The input dataframe.

    Returns:
        pd.DataFrame: Dataframe with missing values handled.
    """
    initial_null_count = data.isnull().sum().sum()
    if initial_null_count > 0:
        logger.warning(f"Found {initial_null_count} missing values. Handling them.")
        # Forward fill and then backward fill to ensure no NaNs remain
        data = data.ffill().bfill()
        final_null_count = data.isnull().sum().sum()
        logger.info(f"Missing values after handling: {final_null_count}.")
    else:
        logger.info("No missing values found in the dataset.")
        
    return data

def normalize_data(data: pd.DataFrame, feature_columns: list[str]) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """
    Normalizes specified numerical features using MinMaxScaler.

    Args:
        data (pd.DataFrame): The input dataframe.
        feature_columns (list[str]): List of column names to normalize.

    Returns:
        Tuple[pd.DataFrame, MinMaxScaler]: The normalized dataframe and the fitted scaler.
    """
    missing_cols = [col for col in feature_columns if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in the dataset: {missing_cols}")

    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Create a copy to avoid SettingWithCopyWarning
    normalized_data = data.copy()
    
    # Fit and transform the specified columns
    normalized_data[feature_columns] = scaler.fit_transform(data[feature_columns])
    
    logger.info(f"Successfully normalized columns: {feature_columns}")
    return normalized_data, scaler

def create_sequences(
    data: np.ndarray, 
    seq_length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts time series data into sequences for LSTM training.

    Args:
        data (np.ndarray): The normalized numerical data array (e.g., just the 'Close' prices).
        seq_length (int): The number of time steps to look back (sequence length).

    Returns:
        Tuple[np.ndarray, np.ndarray]: X (input sequences) and y (target values).
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(data[i + seq_length])
        
    X_arr = np.array(X)
    y_arr = np.array(y)
    
    logger.info(f"Created {len(X_arr)} sequences of length {seq_length}.")
    return X_arr, y_arr

def prepare_data_for_lstm(
    file_path: str,
    target_column: str = 'Close',
    seq_length: int = 60,
    train_split: float = 0.8
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler]]:
    """
    End-to-end pipeline: load, clean, normalize, create sequences, and split.
    
    Args:
        file_path (str): Path to the raw CSV file.
        target_column (str): The column to predict (e.g., 'Close').
        seq_length (int): Number of past days to use for prediction.
        train_split (float): Fraction of data to use for training.
        
    Returns:
        Tuple containing (X_train, y_train, X_test, y_test, scaler) or None if error.
    """
    logger.info("Starting data preparation pipeline for LSTM...")
    
    # 1. Load Data
    data = load_data(file_path)
    if data is None:
        return None
        
    # 2. Handle missing values
    data = handle_missing_values(data)
    
    # Ensure target column exists
    if target_column not in data.columns:
        logger.error(f"Target column '{target_column}' not found in data.")
        return None
        
    # For a simple LSTM, we typically predict based on the target column itself,
    # or a combination of features. We will scale just the target column here
    # for simplicity, but the module is flexible.
    # 3. Normalize Data
    features_to_scale = [target_column]
    normalized_df, scaler = normalize_data(data, features_to_scale)
    
    # Extract the target series as a numpy array for sequence creation
    target_series = normalized_df[target_column].values
    
    # 4. Create sequences
    X, y = create_sequences(target_series, seq_length)
    
    # 5. Split Dataset
    split_idx = int(len(X) * train_split)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Reshape X to match LSTM input shape: (samples, time steps, features)
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    logger.info(f"Data split successful:")
    logger.info(f"  - X_train shape: {X_train.shape}")
    logger.info(f"  - y_train shape: {y_train.shape}")
    logger.info(f"  - X_test shape: {X_test.shape}")
    logger.info(f"  - y_test shape: {y_test.shape}")
    
    return X_train, y_train, X_test, y_test, scaler

if __name__ == "__main__":
    # Example usage
    logger.info("Running preprocessing module in standalone mode.")
    
    # Assuming there's a file saved by data_loader.py
    # Change the filename depending on what data_loader.py actually saved
    # example_file = "../../data/raw/AAPL_raw_...csv"
    logger.info("To test end-to-end, call prepare_data_for_lstm(file_path).")
