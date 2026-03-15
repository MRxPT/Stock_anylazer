"""
Model Training Script for AI Stock Price Prediction System.
This script handles the end-to-end training process including data loading,
model training, validation, progress logging, and loss visualization.
"""

import os
import glob
import logging

import matplotlib.pyplot as plt

# Assuming the modules are in the PYTHONPATH or run from the project root
from src.data.data_loader import fetch_stock_data
from src.data.preprocessing import prepare_data_for_lstm
from src.models.model import build_lstm_model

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

def plot_training_history(history, save_path: str):
    """
    Plots training and validation loss and saves the figure.
    
    Args:
        history: Keras History object returned by model.fit()
        save_path (str): File path where the plot image will be saved.
    """
    logger.info("Generating training loss visualization...")
    plt.figure(figsize=(10, 6))
    
    # Plot training and validation loss
    plt.plot(history.history['loss'], label='Training Loss', color='blue')
    plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
    
    plt.title('Model Loss During Training')
    plt.ylabel('Mean Squared Error (Loss)')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save the plot
    plt.savefig(save_path)
    logger.info(f"Training loss visualization saved to: {save_path}")
    plt.close()

def train(
    ticker: str = "AAPL",
    years: int = 5,
    seq_length: int = 60,
    epochs: int = 20,
    batch_size: int = 32,
    validation_split: float = 0.1
) -> None:
    """
    Main training pipeline. Retrieves data, preprocesses it, builds the model,
    trains it, and saves the artifacts.
    """
    # 1. Ensure output directories exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 2. Fetch Data
    logger.info(f"--- Step 1: Data Collection for {ticker} ---")
    raw_data = fetch_stock_data(ticker=ticker, years=years, output_dir=DATA_DIR)
    if raw_data is None:
        logger.error("Failed to fetch data. Terminating training pipeline.")
        return
        
    # Locate the saved raw data file
    search_pattern = os.path.join(DATA_DIR, f"{ticker}_raw_*.csv")
    csv_files = glob.glob(search_pattern)
    if not csv_files:
        logger.error(f"Could not locate the raw data file for {ticker} in {DATA_DIR}.")
        return
        
    latest_file = max(csv_files, key=os.path.getctime)
    
    # 3. Preprocess Data
    logger.info(f"--- Step 2: Data Preprocessing ---")
    prep_results = prepare_data_for_lstm(
        file_path=latest_file,
        target_column='Close',
        seq_length=seq_length,
        train_split=0.8
    )
    
    if prep_results is None:
        logger.error("Data preprocessing failed. Terminating training pipeline.")
        return
        
    X_train, y_train, X_test, y_test, scaler = prep_results
    
    # 4. Build Model
    logger.info("--- Step 3: Building Model ---")
    model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    
    # 5. Train Model
    logger.info("--- Step 4: Training Model ---")
    logger.info(f"Starting training for {epochs} epochs with batch size {batch_size}...")
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1 # Ensure progress logs (progress bar) are printed to console
    )
    
    # 6. Save Model & Plots
    logger.info("--- Step 5: Saving Artifacts ---")
    model_save_path = os.path.join(MODELS_DIR, f"{ticker}_model.h5")
    model.save(model_save_path)
    logger.info(f"Trained model saved successfully at: {model_save_path}")
    
    plot_save_path = os.path.join(MODELS_DIR, f"{ticker}_training_loss.png")
    plot_training_history(history, plot_save_path)
    
    logger.info("Training pipeline completed successfully.")

if __name__ == "__main__":
    # Example execution
    train(ticker="AAPL", epochs=10)
