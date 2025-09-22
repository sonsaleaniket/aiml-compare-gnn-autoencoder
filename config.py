"""
Configuration file for the GNN vs Autoencoder comparison project.
Contains all hyperparameters and model settings.
"""

# Dataset settings
DATASET_CONFIG = {
    'name': 'mnist',
    'image_size': (28, 28),
    'num_channels': 1,
    'normalize': True
}

# Autoencoder settings
AUTOENCODER_CONFIG = {
    'input_dim': 784,
    'encoding_dim': 64,
    'hidden_dims': [128],
    'epochs': 20,
    'batch_size': 256,
    'learning_rate': 0.001,
    'optimizer': 'adam',
    'loss': 'mse'
}

# GAN settings
GAN_CONFIG = {
    'latent_dim': 100,
    'generator_hidden_dims': [256, 512],
    'discriminator_hidden_dims': [512, 256],
    'epochs': 1000,  # Reduced from 10000 for faster training
    'batch_size': 64,
    'learning_rate': 0.0002,
    'beta_1': 0.5,
    'beta_2': 0.999,
    'discriminator_lr': 0.0002,
    'generator_lr': 0.0002,
    'save_interval': 100,  # Save images every N epochs
    'print_interval': 50   # Print progress every N epochs
}

# Training settings
TRAINING_CONFIG = {
    'use_gpu': True,
    'mixed_precision': True,
    'early_stopping_patience': 50,
    'save_best_model': True
}

# Visualization settings
VISUALIZATION_CONFIG = {
    'num_samples': 16,
    'figsize': (10, 10),
    'save_images': True,
    'image_format': 'png'
}
