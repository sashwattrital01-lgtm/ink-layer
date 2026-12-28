"""Rebuild deterministic offline classifier artifacts from sklearn digits."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from .train import MLP, LinearSoftmax, gradient_check

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "digits-model.npz"
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"
SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits"
)
SEED = 42
EPOCHS = 50
HIDDEN_SIZE = 64
LEARNING_RATE = 0.01
BATCH_SIZE = 64


def build_artifacts() -> dict:
    """Train both classifiers and persist only compact derived holdout data."""
    dataset = load_digits()
    raw_pixels = dataset.images.astype(np.uint8)
    labels = dataset.target.astype(np.int64)
    fingerprint = hashlib.sha256(
        raw_pixels.tobytes() + labels.astype(np.uint8).tobytes()
    ).hexdigest()

    indices = np.arange(labels.size)
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        stratify=labels,
    )
    all_pixels = raw_pixels.reshape(-1, 64).astype(np.float64) / 16.0
    train_x, test_x = all_pixels[train_indices], all_pixels[test_indices]
    train_y, test_y = labels[train_indices], labels[test_indices]

    mlp = MLP(64, HIDDEN_SIZE, 10, seed=SEED)
    mlp_history = mlp.train(
        train_x,
        train_y,
        test_x,
        test_y,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        seed=SEED + 1,
    )
    linear = LinearSoftmax(64, 10)
    linear_history = linear.train(
        train_x,
        train_y,
        test_x,
        test_y,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        seed=SEED + 1,
    )

    mlp_probabilities, mlp_activations = mlp.forward(test_x)
    linear_probabilities = linear.forward(test_x)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ARTIFACT_PATH,
        mlp_W1=mlp.W1,
        mlp_b1=mlp.b1,
        mlp_W2=mlp.W2,
        mlp_b2=mlp.b2,
        linear_W=linear.W,
        linear_b=linear.b,
        test_pixels=test_x.astype(np.float32),
        test_labels=test_y.astype(np.int64),
        train_indices=train_indices.astype(np.int64),
        test_indices=test_indices.astype(np.int64),
        mlp_probabilities=mlp_probabilities,
        linear_probabilities=linear_probabilities,
        mlp_activations=mlp_activations,
        mlp_train_loss=np.asarray(mlp_history["train_loss"], dtype=np.float64),
        mlp_validation_loss=np.asarray(
            mlp_history["validation_loss"], dtype=np.float64
        ),
        mlp_validation_accuracy=np.asarray(
            mlp_history["validation_accuracy"], dtype=np.float64
        ),
        linear_train_loss=np.asarray(linear_history["train_loss"], dtype=np.float64),
        linear_validation_loss=np.asarray(
            linear_history["validation_loss"], dtype=np.float64
        ),
        linear_validation_accuracy=np.asarray(
            linear_history["validation_accuracy"], dtype=np.float64
        ),
        source_fingerprint=np.asarray(fingerprint),
        seed=np.asarray(SEED, dtype=np.int64),
        training_samples=np.asarray(train_y.size, dtype=np.int64),
    )

    checks = gradient_check()
    class_counts = {
        str(digit): int(np.count_nonzero(labels == digit)) for digit in range(10)
    }
    manifest = {
        "dataset": "scikit-learn bundled handwritten digits (8x8 grayscale)",
        "source_url": SOURCE_URL,
        "source_fingerprint_sha256": fingerprint,
        "samples": int(labels.size),
        "input_shape": [8, 8],
        "pixel_range": [0, 16],
        "eda": {
            "class_counts": class_counts,
            "pixel_mean_raw": float(np.mean(raw_pixels)),
            "pixel_nonzero_fraction": float(np.mean(raw_pixels > 0)),
            "pixel_min_raw": int(np.min(raw_pixels)),
            "pixel_max_raw": int(np.max(raw_pixels)),
        },
        "train_samples": int(train_y.size),
        "heldout_samples": int(test_y.size),
        "split": "stratified 80/20, random_state=42",
        "seed": SEED,
        "mlp": {
            "hidden_size": HIDDEN_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
        },
        "linear_baseline": {
            "type": "softmax regression",
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
        },
        "gradient_check": checks,
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    manifest = build_artifacts()
    with np.load(ARTIFACT_PATH, allow_pickle=False) as artifact:
        mlp_accuracy = np.mean(
            np.argmax(artifact["mlp_probabilities"], axis=1) == artifact["test_labels"]
        )
        linear_accuracy = np.mean(
            np.argmax(artifact["linear_probabilities"], axis=1)
            == artifact["test_labels"]
        )
    print(f"Built {ARTIFACT_PATH.relative_to(ROOT)}")
    print(
        f"Stratified held-out accuracy: MLP {mlp_accuracy:.3%}; "
        f"linear {linear_accuracy:.3%}"
    )
    print(
        f"Gradient-check max relative error: {manifest['gradient_check']['max_relative_error']:.3g}"
    )
    print(f"Source SHA-256: {manifest['source_fingerprint_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
