"""
Data Collection Module for AI Stock Price Prediction System.
This module is responsible for downloading historical stock data
from Yahoo Finance and saving it to the raw data directory.
"""

import os
import logging
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Determine the absolute path to the project root directory
# Assuming this script is located at stockmrkt/src/data/data_loader.py
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
DEFAULT_RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

def fetch_stock_data(
    ticker: str,
    years: int = 5,
    output_dir: str = DEFAULT_RAW_DATA_DIR
) -> Optional[pd.DataFrame]:
    """
    Fetches daily stock data for a given ticker from Yahoo Finance.

    Args:
        ticker (str): The stock ticker symbol (e.g., 'AAPL', 'MSFT').
        years (int): Number of years of historical data to fetch. Default is 5.
        output_dir (str): Directory where the raw CSV file will be saved.

    Returns:
        pd.DataFrame or None: The fetched stock data containing Open, High,
                              Low, Close, Volume, or None if an error occurs.
    """
    logger.info(f"Starting data collection for {ticker} over the past {years} years.")
    
    try:
        # Calculate start and end dates based on the requested number of years
        end_date = datetime.today()
        start_date = end_date - timedelta(days=years * 365)
        
        start_date_str = start_date.strftime('%Y-%m-%d')
        end_date_str = end_date.strftime('%Y-%m-%d')
        logger.info(f"Fetching data from {start_date_str} to {end_date_str}.")
        
        # Download data using yfinance
        # yf.download returns a pandas DataFrame
        data = yf.download(
            tickers=ticker,
            start=start_date_str,
            end=end_date_str,
            progress=False
        )
        
        # Check if data is empty
        if data is None or data.empty:
            logger.warning(f"No data found for ticker {ticker} in the specified date range.")
            return None
            
        logger.info("Data successfully downloaded. Processing columns.")
        
        # Flatten multi-index columns if yfinance returns them
        # (yfinance sometimes returns a MultiIndex when downloading multiple tickers
        # or due to recent API changes)
        if isinstance(data.columns, pd.MultiIndex):
            # For a single ticker, we want the field names (usually the first level)
            data.columns = [col[0] for col in data.columns]
            
        # Ensure only required columns are kept
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        
        if missing_columns:
            logger.error(f"Missing expected columns in the fetched data: {missing_columns}")
            logger.debug(f"Available columns were: {list(data.columns)}")
            return None
            
        # Filter dataframe to retain strictly the required columns
        data = data[required_columns]
        
        # Drop rows with NaN values if any occurred during fetching
        original_len = len(data)
        data = data.dropna()
        if len(data) < original_len:
            logger.info(f"Dropped {original_len - len(data)} rows containing NaN values.")
        
        # Ensure output directory exists
        abs_output_dir = os.path.abspath(output_dir)
        os.makedirs(abs_output_dir, exist_ok=True)
        
        # Define the output file path
        file_name = f"{ticker}_raw_{start_date_str}_to_{end_date_str}.csv"
        file_path = os.path.join(abs_output_dir, file_name)
        
        # Save to CSV
        data.to_csv(file_path)
        logger.info(f"Successfully saved {ticker} data with {len(data)} rows to {file_path}")
        
        return data

    except Exception as e:
        logger.error(f"An unexpected error occurred while fetching data for {ticker}: {str(e)}")
        return None

if __name__ == "__main__":
    # Example usage for testing the module directly
    logger.info("Running data_loader module in standalone mode.")
    # Fetch 5 years of Apple stock data
    fetch_stock_data(ticker="AAPL", years=5)
