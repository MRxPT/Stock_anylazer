"""
Feature Engineering Module for AI Stock Price Prediction System.
This module is responsible for generating technical indicators such
as Moving Averages, RSI, Daily Returns, and Volatility to enrich the dataset.
"""

import logging
import numpy as np
import pandas as pd

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def add_moving_averages(data: pd.DataFrame, column: str = 'Close') -> pd.DataFrame:
    """
    Calculates and adds 50-day and 200-day Simple Moving Averages (SMA).
    
    Args:
        data (pd.DataFrame): The input stock dataframe.
        column (str): The column on which to calculate the MA. Default is 'Close'.
        
    Returns:
        pd.DataFrame: Dataframe with 'MA50' and 'MA200' columns added.
    """
    if column not in data.columns:
        logger.warning(f"Column '{column}' not found. Cannot calculate moving averages.")
        return data

    logger.info(f"Calculating MA50 and MA200 based on '{column}'.")
    data['MA50'] = data[column].rolling(window=50).mean()
    data['MA200'] = data[column].rolling(window=200).mean()
    
    return data

def add_rsi(data: pd.DataFrame, column: str = 'Close', periods: int = 14) -> pd.DataFrame:
    """
    Calculates and adds the Relative Strength Index (RSI).
    
    Args:
        data (pd.DataFrame): The input stock dataframe.
        column (str): The column on which to calculate RSI. Default is 'Close'.
        periods (int): The number of periods for RSI calculation. Default is 14.
        
    Returns:
        pd.DataFrame: Dataframe with 'RSI' column added.
    """
    if column not in data.columns:
        logger.warning(f"Column '{column}' not found. Cannot calculate RSI.")
        return data

    logger.info(f"Calculating RSI({periods}) based on '{column}'.")
    
    # Calculate price differences
    delta = data[column].diff()
    
    # Separate gains and losses
    gain = (delta.where(delta > 0, 0)).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    
    # Calculate exponential moving averages for gains and losses
    avg_gain = gain.ewm(com=(periods - 1), min_periods=periods).mean()
    avg_loss = loss.ewm(com=(periods - 1), min_periods=periods).mean()
    
    # Calculate RS and RSI
    rs = avg_gain / (avg_loss + 1e-9)  # Adding epsilon to avoid division by zero
    data['RSI'] = 100 - (100 / (1 + rs))
    
    return data

def add_daily_returns(data: pd.DataFrame, column: str = 'Close') -> pd.DataFrame:
    """
    Calculates and adds the percentage daily returns.
    
    Args:
        data (pd.DataFrame): The input stock dataframe.
        column (str): The column on which to calculate daily returns. Default is 'Close'.
        
    Returns:
        pd.DataFrame: Dataframe with 'Daily_Return' column added.
    """
    if column not in data.columns:
        logger.warning(f"Column '{column}' not found. Cannot calculate daily returns.")
        return data

    logger.info(f"Calculating Daily Returns based on '{column}'.")
    # Percentage change computes (current - previous) / previous
    data['Daily_Return'] = data[column].pct_change()
    
    return data

def add_volatility(data: pd.DataFrame, column: str = 'Daily_Return', window: int = 20) -> pd.DataFrame:
    """
    Calculates and adds rolling volatility (standard deviation of daily returns).
    
    Args:
        data (pd.DataFrame): The input stock dataframe.
        column (str): The column on which to calculate volatility. Default is 'Daily_Return'.
        window (int): The rolling window for standard deviation. Default is 20 days.
        
    Returns:
        pd.DataFrame: Dataframe with 'Volatility' column added.
    """
    if column not in data.columns:
        logger.warning(f"Column '{column}' not found. Ensure daily returns are calculated before volatility.")
        return data

    logger.info(f"Calculating Volatility (rolling std dev of '{column}' over {window} days).")
    data['Volatility'] = data[column].rolling(window=window).std()
    
    return data

def generate_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Main pipeline to generate all required technical indicators.
    
    Args:
        data (pd.DataFrame): The raw or preprocessed stock dataframe.
        
    Returns:
        pd.DataFrame: Processed dataframe with all new feature columns.
    """
    logger.info("Starting feature generation pipeline...")
    
    # Ensure working with a copy to avoid modifying the original dataframe unintentionally
    features_df = data.copy()
    
    # Add features sequentially
    features_df = add_moving_averages(features_df)
    features_df = add_rsi(features_df)
    features_df = add_daily_returns(features_df)
    features_df = add_volatility(features_df)
    
    # Since technical indicators rely on rolling windows (e.g., MA200 needs 200 days),
    # the initial rows will have NaN values. 
    # We log this for transparency but leave it up to the preprocessing module 
    # or the user to handle these NaNs (e.g., dropping them).
    initial_rows = len(features_df)
    features_df.dropna(inplace=True) 
    dropped_rows = initial_rows - len(features_df)
    if dropped_rows > 0:
        logger.info(f"Dropped {dropped_rows} rows containing NaN values generated by rolling indicators.")
    
    logger.info(f"Feature generation complete. Final dataset shape: {features_df.shape}")
    logger.info(f"Columns present: {list(features_df.columns)}")
    
    return features_df

if __name__ == "__main__":
    # Example usage for testing
    logger.info("Running feature_engineering module in standalone mode.")
    logger.info("To test end-to-end, call generate_features(dataframe).")
