"""
Autoencoder model implementation.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from config import AUTOENCODER_CONFIG


class Autoencoder:
    """
    Simple autoencoder for MNIST digit reconstruction.
    """
    
    def __init__(self, config=AUTOENCODER_CONFIG):
        self.config = config
        self.encoder = None
        self.decoder = None
        self.autoencoder = None
        self._build_model()
    
    def _build_model(self):
        """Build the autoencoder architecture."""
        # Encoder
        self.encoder = models.Sequential([
            layers.Input(shape=(self.config['input_dim'],)),
            layers.Dense(self.config['hidden_dims'][0], activation='relu'),
            layers.Dense(self.config['encoding_dim'], activation='relu')
        ], name='encoder')
        
        # Decoder
        self.decoder = models.Sequential([
            layers.Input(shape=(self.config['encoding_dim'],)),
            layers.Dense(self.config['hidden_dims'][0], activation='relu'),
            layers.Dense(self.config['input_dim'], activation='sigmoid')
        ], name='decoder')
        
        # Autoencoder
        self.autoencoder = models.Sequential([
            self.encoder,
            self.decoder
        ], name='autoencoder')
        
        # Compile model
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.config['learning_rate'])
        self.autoencoder.compile(
            optimizer=optimizer,
            loss=self.config['loss']
        )
    
    def train(self, X_train, X_test, verbose=1):
        """
        Train the autoencoder.
        
        Args:
            X_train: Training data
            X_test: Test data
            verbose: Verbosity level
            
        Returns:
            Keras history object
        """
        print("Starting autoencoder training...")
        
        # Add callbacks for better training
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        history = self.autoencoder.fit(
            X_train, X_train,
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            validation_data=(X_test, X_test),
            callbacks=callbacks,
            verbose=verbose
        )
        
        print("Autoencoder training completed!")
        return history
    
    def predict(self, X):
        """Generate reconstructions."""
        return self.autoencoder.predict(X, verbose=0)
    
    def evaluate(self, X_test):
        """
        Evaluate the autoencoder on test data.
        
        Args:
            X_test: Test data
            
        Returns:
            dict: Evaluation metrics
        """
        reconstructed = self.predict(X_test)
        mse = np.mean(np.square(X_test - reconstructed))
        
        return {
            'mse': float(mse),
            'reconstructed': reconstructed
        }
    
    def get_encoder(self):
        """Get the encoder model."""
        return self.encoder
    
    def get_decoder(self):
        """Get the decoder model."""
        return self.decoder
