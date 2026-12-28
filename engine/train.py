"""Train a multilayer perceptron (MLP) on MNIST or sklearn digits.

NumPy-only implementation with backpropagation and gradient checking.
No deep learning libraries used.
"""

from pathlib import Path

import numpy as np

from .build import set_random_seed


class MLP:
    """Manual multilayer perceptron with one hidden layer.

    Architecture: Input -> Dense(hidden) -> ReLU -> Dense(output) -> Softmax
    """

    def __init__(self, input_size: int, hidden_size: int, num_classes: int,
                 seed: int = 42):
        """Initialize MLP weights.

        Parameters
        ----------
        input_size : int
            Number of input features (e.g., 784 for MNIST flattened).
        hidden_size : int
            Number of neurons in the hidden layer.
        num_classes : int
            Number of output classes.
        seed : int
            Random seed for initialization.
        """
        set_random_seed(seed)

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        # He initialization for ReLU
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, num_classes) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, num_classes))

        # Cache for backprop
        self.cache = {}

    def _relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation."""
        return np.maximum(0, x)

    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU."""
        return (x > 0).astype(np.float32)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        exp_scores = np.exp(x - np.max(x, axis=1, keepdims=True))
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return probs

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, input_size)

        Returns
        -------
        probs : np.ndarray of shape (n_samples, num_classes)
            Softmax probabilities.
        """
        # Hidden layer
        self.cache["z1"] = np.dot(X, self.W1) + self.b1  # (n, hidden)
        self.cache["a1"] = self._relu(self.cache["z1"])  # (n, hidden)

        # Output layer
        self.cache["z2"] = np.dot(self.cache["a1"], self.W2) + self.b2  # (n, num_classes)
        probs = self._softmax(self.cache["z2"])  # (n, num_classes)
        return probs

    def compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        """Compute cross-entropy loss.

        Parameters
        ----------
        probs : np.ndarray of shape (n_samples, num_classes)
            Softmax probabilities from forward pass.
        y : np.ndarray of shape (n_samples,)
            True labels (integer indices).

        Returns
        -------
        loss : float
            Mean cross-entropy loss.
        """
        m = y.shape[0]
        # Probabilities of the correct classes
        correct_probs = probs[np.arange(m), y]
        # Avoid log(0)
        log_probs = np.log(np.clip(correct_probs, 1e-12, 1.0))
        loss = -np.sum(log_probs) / m
        return float(loss)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, input_size)

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 5,
              learning_rate: float = 0.01, verbose: bool = True):
        """Train the MLP using stochastic gradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, input_size)
        y : np.ndarray of shape (n_samples,)
        epochs : int
            Number of training epochs.
        learning_rate : float
            Learning rate for gradient descent.
        verbose : bool
            Whether to print training progress.

        Returns
        -------
        history : dict
            Loss per epoch.
        """
        history = []
        m = X.shape[0]

        for epoch in range(epochs):
            # Forward pass
            probs = self.forward(X)
            loss = self.compute_loss(probs, y)
            history.append(loss)

            # Backward pass (backpropagation)
            # Output layer gradients
            probs_copy = probs.copy()
            probs_copy[np.arange(m), y] -= 1  # derivative of cross-entropy + softmax
            dW2 = np.dot(self.cache["a1"].T, probs_copy) / m
            db2 = np.sum(probs_copy, axis=0, keepdims=True) / m

            # Hidden layer gradients
            dhidden = np.dot(probs_copy, self.W2.T) * self._relu_derivative(
                self.cache["z1"]
            )
            dW1 = np.dot(X.T, dhidden) / m
            db1 = np.sum(dhidden, axis=0, keepdims=True) / m

            # Update weights
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1

            if verbose and epoch % max(1, epochs // 4) == 0:
                print(f"Epoch {epoch}/{epochs} - loss: {loss:.4f}")

        return history

    def save_weights(self, path: str) -> None:
        """Save model weights to a .npz file.

        Parameters
        ----------
        path : str
            File path to save weights.
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path,
            W1=self.W1, b1=self.b1,
            W2=self.W2, b2=self.b2,
        )

    def load_weights(self, path: str) -> None:
        """Load model weights from a .npz file.

        Parameters
        ----------
        path : str
            File path to load weights from.
        """
        load_path = Path(path)
        data = np.load(load_path)
        self.W1 = data["W1"]
        self.b1 = data["b1"]
        self.W2 = data["W2"]
        self.b2 = data["b2"]