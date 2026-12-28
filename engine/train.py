"""Small NumPy-only classifiers and gradient checking."""

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def cross_entropy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    chosen = probabilities[np.arange(labels.size), labels]
    return float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))


def _adam_update(parameters, gradients, moments, step, learning_rate):
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    for name, parameter in parameters.items():
        gradient = gradients[name]
        first, second = moments.setdefault(
            name, (np.zeros_like(parameter), np.zeros_like(parameter))
        )
        first *= beta1
        first += (1.0 - beta1) * gradient
        second *= beta2
        second += (1.0 - beta2) * gradient * gradient
        corrected_first = first / (1.0 - beta1**step)
        corrected_second = second / (1.0 - beta2**step)
        parameter -= (
            learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
        )


class MLP:
    """Input -> dense ReLU -> dense softmax classifier."""

    def __init__(
        self, input_size: int, hidden_size: int, num_classes: int, seed: int = 42
    ):
        if min(input_size, hidden_size, num_classes) <= 0:
            raise ValueError("Layer sizes must be positive.")
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.normal(
            0.0, np.sqrt(2.0 / hidden_size), (hidden_size, num_classes)
        )
        self.b2 = np.zeros(num_classes)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes

    def forward(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(inputs @ self.W1 + self.b1, 0.0)
        return softmax(hidden @ self.W2 + self.b2), hidden

    def loss_and_gradients(self, inputs, labels):
        logits_hidden = inputs @ self.W1 + self.b1
        hidden = np.maximum(logits_hidden, 0.0)
        probabilities = softmax(hidden @ self.W2 + self.b2)
        loss = cross_entropy(probabilities, labels)

        output_gradient = probabilities.copy()
        output_gradient[np.arange(labels.size), labels] -= 1.0
        output_gradient /= labels.size
        hidden_gradient = (output_gradient @ self.W2.T) * (logits_hidden > 0.0)
        gradients = {
            "W1": inputs.T @ hidden_gradient,
            "b1": np.sum(hidden_gradient, axis=0),
            "W2": hidden.T @ output_gradient,
            "b2": np.sum(output_gradient, axis=0),
        }
        return loss, gradients

    def train(
        self,
        inputs: np.ndarray,
        labels: np.ndarray,
        validation_inputs: np.ndarray,
        validation_labels: np.ndarray,
        epochs: int = 50,
        learning_rate: float = 0.01,
        batch_size: int = 64,
        seed: int = 43,
    ) -> dict[str, list[float]]:
        _validate_training(inputs, labels, epochs, learning_rate, batch_size)
        rng = np.random.default_rng(seed)
        parameters = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        moments = {}
        step = 0
        history = {"train_loss": [], "validation_loss": [], "validation_accuracy": []}

        for _ in range(epochs):
            for batch_indices in _batches(labels.size, batch_size, rng):
                _, gradients = self.loss_and_gradients(
                    inputs[batch_indices], labels[batch_indices]
                )
                step += 1
                _adam_update(parameters, gradients, moments, step, learning_rate)
            train_probabilities, _ = self.forward(inputs)
            validation_probabilities, _ = self.forward(validation_inputs)
            history["train_loss"].append(cross_entropy(train_probabilities, labels))
            history["validation_loss"].append(
                cross_entropy(validation_probabilities, validation_labels)
            )
            history["validation_accuracy"].append(
                float(
                    np.mean(
                        np.argmax(validation_probabilities, axis=1) == validation_labels
                    )
                )
            )
        return history


class LinearSoftmax:
    """Softmax regression trained by the same minibatch Adam procedure."""

    def __init__(self, input_size: int, num_classes: int):
        self.W = np.zeros((input_size, num_classes), dtype=np.float64)
        self.b = np.zeros(num_classes, dtype=np.float64)

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        return softmax(inputs @ self.W + self.b)

    def train(
        self,
        inputs: np.ndarray,
        labels: np.ndarray,
        validation_inputs: np.ndarray,
        validation_labels: np.ndarray,
        epochs: int = 50,
        learning_rate: float = 0.01,
        batch_size: int = 64,
        seed: int = 43,
    ) -> dict[str, list[float]]:
        _validate_training(inputs, labels, epochs, learning_rate, batch_size)
        rng = np.random.default_rng(seed)
        parameters = {"W": self.W, "b": self.b}
        moments = {}
        step = 0
        history = {"train_loss": [], "validation_loss": [], "validation_accuracy": []}
        for _ in range(epochs):
            for batch_indices in _batches(labels.size, batch_size, rng):
                batch_inputs = inputs[batch_indices]
                batch_labels = labels[batch_indices]
                probabilities = self.forward(batch_inputs)
                probabilities[np.arange(batch_labels.size), batch_labels] -= 1.0
                probabilities /= batch_labels.size
                gradients = {
                    "W": batch_inputs.T @ probabilities,
                    "b": np.sum(probabilities, axis=0),
                }
                step += 1
                _adam_update(parameters, gradients, moments, step, learning_rate)
            train_probabilities = self.forward(inputs)
            validation_probabilities = self.forward(validation_inputs)
            history["train_loss"].append(cross_entropy(train_probabilities, labels))
            history["validation_loss"].append(
                cross_entropy(validation_probabilities, validation_labels)
            )
            history["validation_accuracy"].append(
                float(
                    np.mean(
                        np.argmax(validation_probabilities, axis=1) == validation_labels
                    )
                )
            )
        return history


def _batches(sample_count, batch_size, rng):
    order = rng.permutation(sample_count)
    return (
        order[start : start + batch_size]
        for start in range(0, sample_count, batch_size)
    )


def _validate_training(inputs, labels, epochs, learning_rate, batch_size):
    if inputs.ndim != 2 or labels.ndim != 1 or inputs.shape[0] != labels.size:
        raise ValueError("Training inputs and labels have incompatible shapes.")
    if labels.size == 0:
        raise ValueError("Training data cannot be empty.")
    if epochs <= 0 or batch_size <= 0 or not np.isfinite(learning_rate):
        raise ValueError(
            "Epochs and batch size must be positive; learning rate finite."
        )
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")


def gradient_check(seed: int = 7) -> dict[str, float]:
    """Compare every parameter gradient against a central finite difference."""
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(0.1, 1.0, size=(4, 3))
    labels = np.array([0, 2, 1, 2], dtype=np.int64)
    model = MLP(input_size=3, hidden_size=4, num_classes=3, seed=seed)
    _, analytic = model.loss_and_gradients(inputs, labels)
    parameters = {"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2}
    epsilon = 1e-5
    max_absolute_error = 0.0
    max_relative_error = 0.0

    for name, parameter in parameters.items():
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = cross_entropy(model.forward(inputs)[0], labels)
            parameter[index] = original - epsilon
            minus = cross_entropy(model.forward(inputs)[0], labels)
            parameter[index] = original
            numerical = (plus - minus) / (2.0 * epsilon)
            absolute_error = abs(numerical - analytic[name][index])
            relative_error = absolute_error / max(
                1e-8, abs(numerical) + abs(analytic[name][index])
            )
            max_absolute_error = max(max_absolute_error, absolute_error)
            max_relative_error = max(max_relative_error, relative_error)
    return {
        "max_absolute_error": float(max_absolute_error),
        "max_relative_error": float(max_relative_error),
    }
