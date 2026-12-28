"""Public catalog metadata and controls for Ink Layer."""

SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits"
)


def catalog() -> dict:
    """Describe the fixed offline dataset, evaluation and working controls."""
    return {
        "title": "Ink Layer: a neural network from scratch",
        "description": (
            "See how 8x8 handwritten digit pixels become a prediction, and "
            "compare a NumPy multilayer network with linear softmax regression."
        ),
        "source": (
            "UCI Optical Recognition of Handwritten Digits, 1,797 labeled "
            "8x8 grayscale images; no temporal dimension."
        ),
        "source_url": SOURCE_URL,
        "snapshot": (
            "Scikit-learn bundled digits data; 1,797 images, pixels 0-16; "
            "derived artifact built 2026-12-28."
        ),
        "methods": [
            "Stratified 80/20 split (random seed 42); all scores use the held-out split.",
            "MLP: z1=XW1+b1, h=max(0,z1), z2=hW2+b2, p=softmax(z2).",
            "Mean cross-entropy; backprop uses dZ2=(p-one_hot(y))/batch_size and ReLU derivative 1[z1>0].",
            "Minibatch Adam updates; gradients independently checked by central finite differences.",
            "Linear comparator is softmax regression trained with the same split and optimizer.",
            "Confidence threshold controls selective coverage; class control filters by actual label.",
        ],
        "controls": [
            {
                "key": "model",
                "label": "Model",
                "type": "select",
                "options": [
                    {"value": "mlp", "label": "NumPy neural network"},
                    {"value": "linear", "label": "Linear softmax baseline"},
                ],
                "default": "mlp",
            },
            {
                "key": "confidence",
                "label": "Minimum prediction confidence",
                "type": "range",
                "min": 0.0,
                "max": 0.95,
                "step": 0.05,
                "default": 0.5,
                "unit": "probability",
            },
            {
                "key": "reference_class",
                "label": "Actual digit class",
                "type": "select",
                "options": [
                    {"value": "all", "label": "All digits"},
                    *[
                        {"value": str(digit), "label": f"Digit {digit}"}
                        for digit in range(10)
                    ],
                ],
                "default": "all",
            },
        ],
    }
