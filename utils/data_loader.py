"""
Data loading and preprocessing utilities.
"""

import tensorflow as tf
import numpy as np
from config import DATASET_CONFIG


def load_mnist_data():
    """
    Load and preprocess MNIST dataset.
    
    Returns:
        tuple: (X_train, X_test) normalized and reshaped data
    """
    print("Loading MNIST dataset...")
    (X_train, _), (X_test, _) = tf.keras.datasets.mnist.load_data()
    print(f"Dataset loaded: {X_train.shape[0]} training samples, {X_test.shape[0]} test samples")
    
    # Normalize and flatten images
    X_train = X_train.astype('float32') / 255.
    X_test = X_test.astype('float32') / 255.
    
    # Flatten images
    X_train = X_train.reshape((len(X_train), np.prod(X_train.shape[1:])))
    X_test = X_test.reshape((len(X_test), np.prod(X_test.shape[1:])))
    
    return X_train, X_test


def create_data_generator(data, batch_size):
    """
    Create a data generator for efficient batch processing.
    
    Args:
        data: Input data array
        batch_size: Size of each batch
        
    Yields:
        numpy.ndarray: Batches of data
    """
    while True:
        indices = np.random.randint(0, len(data), batch_size)
        yield data[indices]
