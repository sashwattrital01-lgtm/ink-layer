"""Catalog metadata for the Ink Layer analytical package."""

TITLE = "Ink Layer - Neural Network from Scratch"
DESCRIPTION = "How does a network turn individual pixels into a digit prediction?"
SOURCE = "MNIST dataset / sklearn digits"
SOURCE_URL = "https://github.com/LynxAI/ink-layer"
SNAPSHOT = "2026-12-28"
METHODS = [
    "Linear baseline with closed-form solution",
    "Multilayer perceptron with ReLU activations",
    "Backpropagation of gradients (manual NumPy)",
    "Gradient checking via finite differences",
    "Held-out evaluation and confusion matrix",
]
CONTROLS = [
    {
        "key": "hidden_size",
        "label": "Hidden layer size",
        "type": "range",
        "min": 16,
        "max": 512,
        "step": 32,
        "default": 128,
    },
    {
        "key": "epochs",
        "label": "Training epochs",
        "type": "range",
        "min": 1,
        "max": 20,
        "step": 1,
        "default": 5,
    },
    {
        "key": "learning_rate",
        "label": "Learning rate",
        "type": "range",
        "min": 0.0001,
        "max": 0.1,
        "step": 0.001,
        "default": 0.01,
    },
    {
        "key": "use_sklearn",
        "label": "Use sklearn digits dataset",
        "type": "select",
        "options": [
            {"value": "mnist", "label": "MNIST"},
            {"value": "sklearn", "label": "Sklearn digits"},
        ],
        "default": "mnist",
    },
]


def catalog():
    """Return catalog dict as specified in the engineering contract.

    Returns
    -------
    dict
        {title, description, source, source_url, snapshot, methods, controls}
    """
    return {
        "title": TITLE,
        "description": DESCRIPTION,
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "snapshot": SNAPSHOT,
        "methods": METHODS,
        "controls": CONTROLS,
    }