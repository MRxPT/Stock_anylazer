
import os
import sys
import logging
from typing import List

# Set matplotlib backend to non-interactive to avoid tkinter issues
import matplotlib
matplotlib.use('Agg')

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.models.train_model import train

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def train_multiple_stocks(
    tickers: List[str],
    years: int = 5,
    seq_length: int = 60,
    epochs: int = 20,
    batch_size: int = 32,
    validation_split: float = 0.1
) -> None:
    """
    Train models for multiple stock tickers.

    Args:
        tickers: List of stock symbols (e.g., ['AAPL', 'TSLA', 'MSFT'])
        years: Number of years of historical data
        seq_length: Sequence length for LSTM
        epochs: Number of training epochs
        batch_size: Batch size for training
        validation_split: Validation split ratio
    """
    logger.info(f"Starting training for {len(tickers)} stocks: {tickers}")

    for ticker in tickers:
        logger.info(f"--- Training model for {ticker} ---")
        try:
            train(
                ticker=ticker.upper(),
                years=years,
                seq_length=seq_length,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split
            )
            logger.info(f"Successfully trained model for {ticker}")
        except Exception as e:
            logger.error(f"Failed to train model for {ticker}: {str(e)}")
            continue

    logger.info("Training completed for all stocks")

if __name__ == "__main__":
    # List of stock symbols to train
    STOCK_SYMBOLS = ["AAPL", "TSLA", "MSFT", "GOOGL", "AMZN"]

    # Training parameters
    YEARS_HISTORY = 5
    SEQUENCE_LENGTH = 60
    EPOCHS = 20
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.1

    train_multiple_stocks(
        tickers=STOCK_SYMBOLS,
        years=YEARS_HISTORY,
        seq_length=SEQUENCE_LENGTH,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )