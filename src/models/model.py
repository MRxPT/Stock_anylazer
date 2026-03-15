"""
Model Architecture Module for AI Stock Price Prediction System.
This module defines the LSTM neural network architecture using TensorFlow/Keras.
It includes functions to build and compile the model.
"""

import logging
from typing import Tuple

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Input

# Configure basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def build_lstm_model(input_shape: Tuple[int, int]) -> Sequential:
    """
    Builds and compiles an LSTM neural network for stock price prediction.
    
    Architecture summary:
    1. Input layer designed for 3D time series data (samples, time_steps, features).
    2. First LSTM layer with 50 units (returns sequences for the next LSTM layer).
    3. First Dropout layer (20%) to prevent overfitting.
    4. Second LSTM layer with 50 units (returns only the final output).
    5. Second Dropout layer (20%) for further regularization.
    6. Dense output layer consisting of 1 neuron (predicts the stock price).
    
    The model is compiled using the Adam optimizer and Mean Squared Error (MSE) loss.
    
    Args:
        input_shape (Tuple[int, int]): A tuple of (time_steps, number_of_features).
                                       This corresponds to the shape per sample.
                                       
    Returns:
        Sequential: A compiled Keras Sequential model.
    """
    logger.info(f"Building LSTM model with input shape: {input_shape}")
    
    model = Sequential()
    
    # 1. Input Layer
    # The Input layer explicitly defines the expected shape of the input data.
    # We pass (time_steps, features) because Keras handles the batch_size dimension implicitly.
    model.add(Input(shape=input_shape))
    
    # 2. First LSTM Layer
    # We use 50 units/neurons. 'return_sequences=True' is crucial here because
    # the subsequent layer is also an LSTM, which expects a 3D sequence as input 
    # rather than a 2D flat vector.
    model.add(LSTM(units=50, return_sequences=True, name="lstm_layer_1"))
    
    # 3. First Dropout Layer
    # Sets 20% of inputs to 0 at each update during training time,
    # which helps prevent overfitting by forcing the model to learn robust features.
    model.add(Dropout(rate=0.2, name="dropout_layer_1"))
    
    # 4. Second LSTM Layer
    # We use 50 units. 'return_sequences=False' (default) because we only need 
    # the final hidden state to feed into our dense output later.
    model.add(LSTM(units=50, return_sequences=False, name="lstm_layer_2"))
    
    # 5. Second Dropout Layer
    # Another 20% dropout for additional regularization before the final output.
    model.add(Dropout(rate=0.2, name="dropout_layer_2"))
    
    # 6. Dense Output Layer
    # A fully connected layer with a single unit, since we are predicting exactly
    # one continuous value (the stock price for the next time step).
    model.add(Dense(units=1, name="dense_output_layer"))
    
    # 7. Compile the model
    # Adam optimizer is an efficient, adaptive learning rate optimization algorithm.
    # Mean Squared Error (MSE) is the standard loss function for regression tasks.
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    logger.info("LSTM model successfully built and compiled.")
    
    # Log a summary of the model architecture to the console
    model.summary(print_fn=logger.info)
    
    return model

if __name__ == "__main__":
    # Example usage for testing the module directly
    logger.info("Running model module in standalone mode.")
    
    # Assuming standard sequence length of 60 days and 1 feature (e.g., 'Close' price)
    example_time_steps = 60
    example_features = 1
    
    logger.info(f"Testing compilation with {example_time_steps} time steps and {example_features} feature...")
    _ = build_lstm_model(input_shape=(example_time_steps, example_features))
