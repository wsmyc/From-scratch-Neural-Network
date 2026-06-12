# MNIST Neural Network Classifier

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/NumPy-1.21+-green.svg" alt="NumPy">
  <img src="https://img.shields.io/badge/Pandas-1.3+-orange.svg" alt="Pandas">
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
</p>

A fully-connected feedforward neural network built from scratch using **NumPy** to classify handwritten digits (0–9) from the classic [MNIST dataset](http://yann.lecun.com/exdb/mnist/). This project implements a complete deep learning pipeline — including forward propagation, backpropagation, and gradient descent — with no external deep learning frameworks.

---

## Architecture

| Layer | Input Size | Output Size | Activation |
|-------|-----------|-------------|------------|
| Input | 784 (28×28 pixels) | — | — |
| Hidden | 784 | 10 | ReLU |
| Output | 10 | 10 | Softmax |

- **Loss Function:** Cross-Entropy (implicit via softmax + one-hot)
- **Optimizer:** Batch Gradient Descent
- **Weight Initialization:** Gaussian (σ = 0.01) for controlled initial activations
- **Bias Initialization:** Zeros

---

## Installation

### Prerequisites

- Python 3.8 or higher
- Git (for cloning)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/mnist-neural-network.git
cd mnist-neural-network

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install numpy pandas
```

> **Note:** This project intentionally avoids heavy ML frameworks. The only dependencies are `numpy` and `pandas`.

---

## Dataset

The project uses the [MNIST CSV dataset](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv), which contains:

| File | Samples | Description |
|------|---------|-------------|
| `mnist_train.csv` | 60,000 | Training images with labels |
| `mnist_test.csv` | 10,000 | Test images with labels |

Each row represents a 28×28 grayscale image flattened to 784 pixels, with the first column being the digit label (0–9).

> The dataset is managed via **Git LFS**. Ensure you have [Git LFS installed](https://git-lfs.github.com/) before cloning.

---

## Usage

### Quick Start

Simply run the training script:

```bash
python model.py
```

The script will:
1. Load and shuffle the training data
2. Split into train (59,000) and dev (1,000) sets
3. Normalize pixel values to [0, 1]
4. Train the network for 500 iterations
5. Print accuracy every 10 iterations

### Expected Output

```
Iteration:  0
Accuracy:  0.1022
Iteration:  10
Accuracy:  0.4523
Iteration:  20
Accuracy:  0.6789
...
Iteration:  490
Accuracy:  0.8912
```

---

## Training

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `iterations` | 500 | Total training epochs |
| `alpha` (learning rate) | 0.1 | Gradient descent step size |
| `hidden_units` | 10 | Neurons in hidden layer |
| `output_units` | 10 | Classes (digits 0–9) |
| `weight_scale` | 0.01 | Std dev for Gaussian init |

### Why These Choices?

- **Small weight initialization (0.01):** Keeps initial Z values in a healthy range for ReLU, preventing dead neurons from large negative pre-activations.
- **Learning rate 0.1:** Fast convergence without overshooting on this small architecture.
- **500 iterations:** Sufficient for this shallow network to reach ~85–90% accuracy on MNIST.

### Customizing Training

Modify the last line in `model.py`:

```python
# More iterations, lower learning rate for finer convergence
W1, b1, W2, b2 = gradient_descent(X_train, Y_train, iterations=1000, alpha=0.05)
```

---

## Results

Typical performance on a correctly configured run:

| Metric | Value |
|--------|-------|
| **Training Accuracy** | ~85–90% |
| **Dev Accuracy** | ~84–89% |
| **Training Time** | ~30–60 seconds (CPU) |

> **Note:** With only 10 hidden units, this is a minimal baseline. Modern deep networks (CNNs with 100K+ parameters) achieve >99% on MNIST. This project prioritizes educational clarity over state-of-the-art performance.

---

## Project Structure

```
mnist-neural-network/
│
├── model.py                    # Main training script & neural network implementation
├── .gitattributes              # Git LFS configuration for CSV files
├── README.md                   # This file
│
└── mnistcsv/
    ├── mnist_train.csv         # Training dataset (Git LFS)
    └── mnist_test.csv          # Test dataset (Git LFS)
```

### File Descriptions

| File | Purpose |
|------|---------|
| `model.py` | Complete implementation: data loading, preprocessing, forward/backward propagation, weight updates, and training loop |
| `mnistcsv/mnist_train.csv` | 60,000 labeled training samples |
| `mnistcsv/mnist_test.csv` | 10,000 labeled test samples |
| `.gitattributes` | Configures Git LFS tracking for large CSV files |

---

## Theory & Implementation

### Forward Propagation

```
Z1 = W1 · X + b1
A1 = ReLU(Z1)
Z2 = W2 · A1 + b2
A2 = Softmax(Z2)
```

### Backpropagation

Gradients are computed manually using the chain rule:

```
dZ2 = A2 - Y_one_hot
dW2 = (1/m) * dZ2 · A1ᵀ
db2 = (1/m) * Σ(dZ2, axis=1)
dZ1 = (W2ᵀ · dZ2) ⊙ ReLU'(Z1)
dW1 = (1/m) * dZ1 · Xᵀ
db1 = (1/m) * Σ(dZ1, axis=1)
```

### Key Implementation Details

- **Transpose convention:** Data is transposed so that columns represent individual samples, enabling efficient matrix operations across the entire batch.
- **Numerically stable softmax:** Subtracts the max value before exponentiation to prevent overflow.
- **ReLU derivative:** `(Z > 0).astype(float)` — simple and efficient.


## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [Yann LeCun](http://yann.lecun.com/) and collaborators for the original MNIST dataset
- [Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) for the CSV-formatted version
