"""
Visualization utilities for monitoring training progress and results.
"""

import matplotlib.pyplot as plt
import numpy as np
from config import VISUALIZATION_CONFIG


def plot_training_history(history, title="Training History"):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Keras history object
        title: Plot title
    """
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    if 'accuracy' in history.history:
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history.history:
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title(f'{title} - Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.show()


def plot_reconstructions(original, reconstructed, num_samples=8):
    """
    Plot original and reconstructed images side by side.
    
    Args:
        original: Original images
        reconstructed: Reconstructed images
        num_samples: Number of samples to display
    """
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 4))
    
    for i in range(num_samples):
        # Original images
        axes[0, i].imshow(original[i].reshape(28, 28), cmap='gray')
        axes[0, i].set_title('Original')
        axes[0, i].axis('off')
        
        # Reconstructed images
        axes[1, i].imshow(reconstructed[i].reshape(28, 28), cmap='gray')
        axes[1, i].set_title('Reconstructed')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_generated_images(generator, latent_dim, num_samples=16, epoch=None):
    """
    Plot generated images from the GAN generator.
    
    Args:
        generator: Trained generator model
        latent_dim: Dimension of latent space
        num_samples: Number of samples to generate
        epoch: Current epoch (for title)
    """
    # Generate random noise
    noise = np.random.normal(0, 1, (num_samples, latent_dim))
    
    # Generate images
    generated_images = generator.predict(noise, verbose=0)
    
    # Create grid
    rows = int(np.sqrt(num_samples))
    cols = int(np.ceil(num_samples / rows))
    
    fig, axes = plt.subplots(rows, cols, figsize=VISUALIZATION_CONFIG['figsize'])
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        row = i // cols
        col = i % cols
        axes[row, col].imshow(generated_images[i].reshape(28, 28), cmap='gray')
        axes[row, col].axis('off')
    
    # Hide empty subplots
    for i in range(num_samples, rows * cols):
        row = i // cols
        col = i % cols
        axes[row, col].axis('off')
    
    title = f"Generated Images"
    if epoch is not None:
        title += f" - Epoch {epoch}"
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_loss_curves(d_losses, g_losses, title="GAN Training Progress"):
    """
    Plot discriminator and generator loss curves.
    
    Args:
        d_losses: List of discriminator losses
        g_losses: List of generator losses
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    plt.plot(d_losses, label='Discriminator Loss', alpha=0.7)
    plt.plot(g_losses, label='Generator Loss', alpha=0.7)
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()
