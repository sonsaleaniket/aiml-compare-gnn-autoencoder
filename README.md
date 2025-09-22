# GNN vs Autoencoder Comparison

A comprehensive comparison between Graph Neural Networks (GNN) and Autoencoders on the MNIST dataset, with optimized GAN implementation for faster training.

## Project Structure

```
├── main.py                 # Main execution script
├── config.py              # Configuration and hyperparameters
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── models/
│   ├── __init__.py
│   ├── autoencoder.py    # Autoencoder implementation
│   └── gan.py           # Optimized GAN implementation
└── utils/
    ├── __init__.py
    ├── data_loader.py    # Data loading utilities
    └── visualization.py  # Visualization utilities
```

## Features

### Autoencoder
- Simple encoder-decoder architecture
- MNIST digit reconstruction
- Mean Squared Error (MSE) evaluation
- Training progress visualization

### Optimized GAN
- Improved generator and discriminator architectures
- Batch normalization for training stability
- Label smoothing for better convergence
- Early stopping to prevent overfitting
- Reduced training time (1000 epochs vs 10000)
- Better loss monitoring and visualization

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sonsaleaniket/aiml-compare-gnn-autoencoder.git
cd aiml_compare_gnn_autoencoder
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Complete Comparison
```bash
python main.py
```

This will:
1. Load and preprocess MNIST data
2. Train the autoencoder
3. Train the optimized GAN
4. Compare performance metrics
5. Generate visualizations

### Individual Model Training

#### Autoencoder Only
```python
from models.autoencoder import Autoencoder
from utils.data_loader import load_mnist_data

X_train, X_test = load_mnist_data()
autoencoder = Autoencoder()
history = autoencoder.train(X_train, X_test)
results = autoencoder.evaluate(X_test)
```

#### GAN Only
```python
from models.gan import OptimizedGAN
from utils.data_loader import load_mnist_data

X_train, X_test = load_mnist_data()
gan = OptimizedGAN()
gan.train(X_train)
generated_images = gan.generate_samples(16)
```

## Configuration

Modify `config.py` to adjust hyperparameters:

- **Autoencoder**: epochs, batch_size, learning_rate, architecture
- **GAN**: epochs, batch_size, learning_rates, architecture, training intervals
- **Training**: GPU usage, mixed precision, early stopping
- **Visualization**: sample counts, image formats, figure sizes

## Performance Optimizations

### GAN Improvements
1. **Reduced Epochs**: 1000 instead of 10000 for faster training
2. **Better Architecture**: Added batch normalization and dropout
3. **Improved Training**: Label smoothing and separate optimizers
4. **Early Stopping**: Prevents overfitting and saves time
5. **Efficient Monitoring**: Reduced print frequency

### General Optimizations
1. **Modular Design**: Separate concerns for better maintainability
2. **Configuration Management**: Centralized hyperparameters
3. **Progress Monitoring**: Better visualization and logging
4. **Memory Efficiency**: Optimized data loading and processing

## Results

The optimized implementation provides:
- **Faster Training**: ~10x reduction in GAN training time
- **Better Convergence**: Improved loss curves and stability
- **Comprehensive Comparison**: Side-by-side performance metrics
- **Rich Visualizations**: Training progress and generated samples

## Dependencies

- Python 3.8+
- TensorFlow 2.10+
- NumPy 1.21+
- Matplotlib 3.5+
- Scikit-learn 1.1+

## License

This project is open source and available under the MIT License.
