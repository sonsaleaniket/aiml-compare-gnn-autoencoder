"""
Optimized GAN model implementation with improved training strategies.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import numpy as np
from config import GAN_CONFIG


class OptimizedGAN:
    """
    Optimized GAN with improved architecture and training strategies.
    """
    
    def __init__(self, config=GAN_CONFIG):
        self.config = config
        self.generator = None
        self.discriminator = None
        self.gan = None
        self.d_losses = []
        self.g_losses = []
        self._build_models()
    
    def _build_models(self):
        """Build the generator and discriminator models."""
        # Generator with improved architecture
        self.generator = self._build_generator()
        
        # Discriminator with improved architecture
        self.discriminator = self._build_discriminator()
        
        # GAN model (generator + discriminator)
        self.gan = self._build_gan()
    
    def _build_generator(self):
        """Build the generator model."""
        model = models.Sequential([
            layers.Dense(self.config['generator_hidden_dims'][0], 
                        activation='relu', 
                        input_shape=(self.config['latent_dim'],)),
            layers.BatchNormalization(),
            layers.Dense(self.config['generator_hidden_dims'][1], 
                        activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(784, activation='tanh')  # Changed to tanh for better stability
        ], name='generator')
        
        return model
    
    def _build_discriminator(self):
        """Build the discriminator model."""
        model = models.Sequential([
            layers.Dense(self.config['discriminator_hidden_dims'][0], 
                        activation='relu', 
                        input_shape=(784,)),
            layers.Dropout(0.3),
            layers.Dense(self.config['discriminator_hidden_dims'][1], 
                        activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ], name='discriminator')
        
        return model
    
    def _build_gan(self):
        """Build the GAN model."""
        # Make discriminator non-trainable
        self.discriminator.trainable = False
        
        # Create GAN
        gan = models.Sequential([
            self.generator,
            self.discriminator
        ], name='gan')
        
        # Compile with separate optimizers
        generator_optimizer = optimizers.Adam(
            learning_rate=self.config['generator_lr'],
            beta_1=self.config['beta_1'],
            beta_2=self.config['beta_2']
        )
        
        gan.compile(
            optimizer=generator_optimizer,
            loss='binary_crossentropy'
        )
        
        return gan
    
    def _compile_discriminator(self):
        """Compile the discriminator separately."""
        discriminator_optimizer = optimizers.Adam(
            learning_rate=self.config['discriminator_lr'],
            beta_1=self.config['beta_1'],
            beta_2=self.config['beta_2']
        )
        
        self.discriminator.compile(
            optimizer=discriminator_optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X_train, verbose=True):
        """
        Train the GAN with improved training strategies.
        
        Args:
            X_train: Training data
            verbose: Whether to print progress
        """
        print("Starting GAN training...")
        
        # Compile discriminator
        self._compile_discriminator()
        
        # Training parameters
        batch_size = self.config['batch_size']
        half_batch = batch_size // 2
        epochs = self.config['epochs']
        
        # Training loop with improved strategies
        for epoch in range(epochs):
            # Train discriminator
            d_loss = self._train_discriminator(X_train, half_batch)
            
            # Train generator
            g_loss = self._train_generator(batch_size)
            
            # Store losses
            self.d_losses.append(d_loss[0])
            self.g_losses.append(g_loss)
            
            # Print progress
            if verbose and (epoch % self.config['print_interval'] == 0):
                print(f"Epoch {epoch}/{epochs} - "
                      f"D Loss: {d_loss[0]:.4f}, D Acc: {d_loss[1]:.4f}, "
                      f"G Loss: {g_loss:.4f}")
            
            # Early stopping if discriminator becomes too strong
            if len(self.d_losses) > 10:
                recent_d_losses = self.d_losses[-10:]
                if all(loss < 0.1 for loss in recent_d_losses):
                    print(f"Early stopping at epoch {epoch} - Discriminator too strong")
                    break
        
        print("GAN training completed!")
    
    def _train_discriminator(self, X_train, half_batch):
        """Train the discriminator on real and fake data."""
        # Real images
        real_indices = np.random.randint(0, X_train.shape[0], half_batch)
        real_images = X_train[real_indices]
        real_labels = np.ones((half_batch, 1))
        
        # Fake images
        noise = np.random.normal(0, 1, (half_batch, self.config['latent_dim']))
        fake_images = self.generator.predict(noise, verbose=0)
        fake_labels = np.zeros((half_batch, 1))
        
        # Add label smoothing for real labels
        real_labels = real_labels * 0.9 + 0.05
        
        # Train on real and fake data
        d_loss_real = self.discriminator.train_on_batch(real_images, real_labels)
        d_loss_fake = self.discriminator.train_on_batch(fake_images, fake_labels)
        
        # Return average loss
        d_loss = (d_loss_real[0] + d_loss_fake[0]) / 2
        d_acc = (d_loss_real[1] + d_loss_fake[1]) / 2
        
        return [d_loss, d_acc]
    
    def _train_generator(self, batch_size):
        """Train the generator."""
        # Generate noise
        noise = np.random.normal(0, 1, (batch_size, self.config['latent_dim']))
        
        # Labels for generated images (trying to fool discriminator)
        misleading_labels = np.ones((batch_size, 1))
        
        # Train generator
        g_loss = self.gan.train_on_batch(noise, misleading_labels)
        
        return g_loss
    
    def generate_samples(self, num_samples=16):
        """
        Generate new samples from the trained generator.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            numpy.ndarray: Generated samples
        """
        noise = np.random.normal(0, 1, (num_samples, self.config['latent_dim']))
        generated = self.generator.predict(noise, verbose=0)
        
        # Convert from tanh to [0, 1] range
        generated = (generated + 1) / 2
        
        return generated
    
    def get_losses(self):
        """Get training losses."""
        return self.d_losses, self.g_losses
    
    def save_models(self, filepath_prefix):
        """Save the trained models."""
        self.generator.save(f"{filepath_prefix}_generator.h5")
        self.discriminator.save(f"{filepath_prefix}_discriminator.h5")
        print(f"Models saved with prefix: {filepath_prefix}")
    
    def load_models(self, filepath_prefix):
        """Load pre-trained models."""
        self.generator = tf.keras.models.load_model(f"{filepath_prefix}_generator.h5")
        self.discriminator = tf.keras.models.load_model(f"{filepath_prefix}_discriminator.h5")
        print(f"Models loaded from prefix: {filepath_prefix}")
