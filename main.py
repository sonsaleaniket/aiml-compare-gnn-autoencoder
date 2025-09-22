"""
Main script for comparing Autoencoder and GAN performance on MNIST dataset.
"""

import numpy as np
import time
from models.autoencoder import Autoencoder
from models.gan import OptimizedGAN
from utils.data_loader import load_mnist_data
from utils.visualization import (
    plot_training_history, 
    plot_reconstructions, 
    plot_generated_images, 
    plot_loss_curves
)
from config import AUTOENCODER_CONFIG, GAN_CONFIG


def run_autoencoder_experiment(X_train, X_test):
    """
    Run the autoencoder experiment.
    
    Args:
        X_train: Training data
        X_test: Test data
        
    Returns:
        dict: Results including model, history, and metrics
    """
    print("\n" + "="*50)
    print("AUTOENCODER EXPERIMENT")
    print("="*50)
    
    # Create and train autoencoder
    autoencoder = Autoencoder(AUTOENCODER_CONFIG)
    
    start_time = time.time()
    history = autoencoder.train(X_train, X_test, verbose=1)
    training_time = time.time() - start_time
    
    # Evaluate
    results = autoencoder.evaluate(X_test)
    results['training_time'] = training_time
    results['model'] = autoencoder
    
    print(f"Autoencoder Results:")
    print(f"  - MSE: {results['mse']:.6f}")
    print(f"  - Training Time: {training_time:.2f} seconds")
    
    return results


def run_gan_experiment(X_train):
    """
    Run the GAN experiment.
    
    Args:
        X_train: Training data
        
    Returns:
        dict: Results including model and losses
    """
    print("\n" + "="*50)
    print("GAN EXPERIMENT")
    print("="*50)
    
    # Create and train GAN
    gan = OptimizedGAN(GAN_CONFIG)
    
    start_time = time.time()
    gan.train(X_train, verbose=True)
    training_time = time.time() - start_time
    
    # Get losses
    d_losses, g_losses = gan.get_losses()
    
    results = {
        'model': gan,
        'd_losses': d_losses,
        'g_losses': g_losses,
        'training_time': training_time,
        'final_d_loss': d_losses[-1] if d_losses else 0,
        'final_g_loss': g_losses[-1] if g_losses else 0
    }
    
    print(f"GAN Results:")
    print(f"  - Final D Loss: {results['final_d_loss']:.4f}")
    print(f"  - Final G Loss: {results['final_g_loss']:.4f}")
    print(f"  - Training Time: {training_time:.2f} seconds")
    
    return results


def compare_results(autoencoder_results, gan_results):
    """
    Compare and display results from both experiments.
    
    Args:
        autoencoder_results: Results from autoencoder experiment
        gan_results: Results from GAN experiment
    """
    print("\n" + "="*50)
    print("COMPARISON RESULTS")
    print("="*50)
    
    print(f"{'Metric':<20} {'Autoencoder':<15} {'GAN':<15}")
    print("-" * 50)
    print(f"{'Training Time (s)':<20} {autoencoder_results['training_time']:<15.2f} {gan_results['training_time']:<15.2f}")
    print(f"{'MSE':<20} {autoencoder_results['mse']:<15.6f} {'N/A':<15}")
    print(f"{'Final D Loss':<20} {'N/A':<15} {gan_results['final_d_loss']:<15.4f}")
    print(f"{'Final G Loss':<20} {'N/A':<15} {gan_results['final_g_loss']:<15.4f}")
    
    # Performance comparison
    print(f"\nPerformance Analysis:")
    if autoencoder_results['training_time'] < gan_results['training_time']:
        print(f"  - Autoencoder trained {gan_results['training_time']/autoencoder_results['training_time']:.1f}x faster")
    else:
        print(f"  - GAN trained {autoencoder_results['training_time']/gan_results['training_time']:.1f}x faster")
    
    print(f"  - Autoencoder MSE: {autoencoder_results['mse']:.6f} (lower is better)")
    print(f"  - GAN convergence: D={gan_results['final_d_loss']:.4f}, G={gan_results['final_g_loss']:.4f}")


def visualize_results(autoencoder_results, gan_results, X_test):
    """
    Create visualizations for both models.
    
    Args:
        autoencoder_results: Results from autoencoder experiment
        gan_results: Results from GAN experiment
        X_test: Test data for visualization
    """
    print("\n" + "="*50)
    print("GENERATING VISUALIZATIONS")
    print("="*50)
    
    # Autoencoder visualizations
    print("Creating autoencoder visualizations...")
    
    # Plot training history
    plot_training_history(autoencoder_results['model'].autoencoder.history, "Autoencoder")
    
    # Plot reconstructions
    reconstructed = autoencoder_results['reconstructed']
    plot_reconstructions(X_test[:8], reconstructed[:8])
    
    # GAN visualizations
    print("Creating GAN visualizations...")
    
    # Plot loss curves
    plot_loss_curves(gan_results['d_losses'], gan_results['g_losses'], "GAN Training Progress")
    
    # Plot generated images
    generated_images = gan_results['model'].generate_samples(16)
    plot_generated_images(gan_results['model'].generator, GAN_CONFIG['latent_dim'], 16, "Final")
    
    print("Visualizations completed!")


def main():
    """Main execution function."""
    print("GNN vs Autoencoder Comparison on MNIST Dataset")
    print("=" * 60)
    
    # Load data
    X_train, X_test = load_mnist_data()
    
    # Run experiments
    autoencoder_results = run_autoencoder_experiment(X_train, X_test)
    gan_results = run_gan_experiment(X_train)
    
    # Compare results
    compare_results(autoencoder_results, gan_results)
    
    # Create visualizations
    visualize_results(autoencoder_results, gan_results, X_test)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*60)


if __name__ == "__main__":
    main()
