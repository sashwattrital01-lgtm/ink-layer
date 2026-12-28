import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

import engine
from engine.build import MANIFEST_PATH
from engine.predict import _artifact, predict_pixels
from engine.train import MLP, gradient_check


def test_gradient_check():
    result = gradient_check()
    assert result["max_relative_error"] < 1e-5
    assert result["max_absolute_error"] < 1e-7


def test_training_reduces_loss_and_is_repeatable():
    inputs = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2], [0.1, 0.9]])
    labels = np.array([0, 1, 0, 1])
    model = MLP(2, 5, 2, seed=3)
    history = model.train(
        inputs, labels, inputs, labels, epochs=20, batch_size=4, seed=8
    )
    second = MLP(2, 5, 2, seed=3)
    second_history = second.train(
        inputs, labels, inputs, labels, epochs=20, batch_size=4, seed=8
    )
    assert history["train_loss"][-1] < history["train_loss"][0]
    np.testing.assert_array_equal(model.W1, second.W1)
    assert history == second_history


def test_analyze_is_finite_and_repeatable_without_training():
    result = engine.analyze({})
    assert len(result["metrics"]) == 4
    assert len(result["chart"]["points"]) == 50
    assert result["rows"]
    assert result["extra"]["input_shape"] == [8, 8]
    assert result["extra"]["heldout_samples"] == 360
    assert result["extra"]["examples"]
    assert len(result["extra"]["confusion_matrix"]) == 10
    json.dumps(result, allow_nan=False)
    assert engine.analyze({}) == result
    assert (
        next(m for m in result["metrics"] if m["label"] == "mlp_accuracy")["value"]
        > 80.0
    )


def test_artifact_data_integrity_and_holdout_isolation():
    dataset = load_digits()
    indices = np.arange(dataset.target.size)
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=dataset.target,
    )
    artifact = _artifact()
    manifest = json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))
    assert np.intersect1d(train_indices, test_indices).size == 0
    np.testing.assert_array_equal(artifact["train_indices"], train_indices)
    np.testing.assert_array_equal(artifact["test_indices"], test_indices)
    np.testing.assert_array_equal(artifact["test_labels"], dataset.target[test_indices])
    np.testing.assert_array_equal(
        artifact["test_pixels"],
        dataset.images[test_indices].reshape(-1, 64) / 16.0,
    )
    assert np.all((artifact["test_pixels"] >= 0.0) & (artifact["test_pixels"] <= 1.0))
    fingerprint = hashlib.sha256(
        dataset.images.astype(np.uint8).tobytes()
        + dataset.target.astype(np.uint8).tobytes()
    ).hexdigest()
    assert manifest["source_fingerprint_sha256"] == fingerprint
    assert sum(manifest["eda"]["class_counts"].values()) == 1797
    assert manifest["eda"]["pixel_min_raw"] == 0
    assert manifest["eda"]["pixel_max_raw"] == 16


def test_controls_change_measurements_and_filter_evidence():
    default = engine.analyze({})
    linear = engine.analyze({"model": "linear"})
    digit_zero = engine.analyze({"reference_class": "0"})
    strict_confidence = engine.analyze({"confidence": 0.9})

    assert linear["extra"]["model"] == "linear"
    assert linear["metrics"] != default["metrics"]
    assert (
        digit_zero["extra"]["selected_samples"] < default["extra"]["selected_samples"]
    )
    assert digit_zero["extra"]["reference_class"] == "0"
    assert (
        strict_confidence["extra"]["selected_samples"]
        < default["extra"]["selected_samples"]
    )
    assert strict_confidence["chart"]["points"]
    for result in (linear, digit_zero, strict_confidence):
        assert len(result["metrics"]) == 4
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "params",
    [
        {"model": "not-a-model"},
        {"confidence": 0.52},
        {"confidence": float("nan")},
        {"reference_class": 10},
        {"unexpected": True},
    ],
)
def test_analyze_rejects_invalid_controls(params):
    with pytest.raises(ValueError):
        engine.analyze(params)


def test_predict_shapes_values_and_validation():
    pixels = np.zeros(64, dtype=np.float64).tolist()
    prediction = predict_pixels(pixels)
    assert prediction["digit"] in range(10)
    assert len(prediction["probabilities"]) == 10
    assert len(prediction["activations"]) == 64
    assert all(math.isfinite(value) for value in prediction["probabilities"])
    assert sum(prediction["probabilities"]) == pytest.approx(1.0)

    linear = predict_pixels(pixels, model="linear")
    assert len(linear["activations"]) == 0
    with pytest.raises(ValueError):
        predict_pixels([0.0] * 63)
    with pytest.raises(ValueError):
        predict_pixels([1.1] * 64)
    with pytest.raises(ValueError):
        predict_pixels([float("inf")] + [0.0] * 63)


def test_prediction_matches_precomputed_holdout_artifact():
    artifact = _artifact()
    result = predict_pixels(artifact["test_pixels"][0].tolist())
    np.testing.assert_allclose(
        result["probabilities"], artifact["mlp_probabilities"][0], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        result["activations"], artifact["mlp_activations"][0], rtol=0, atol=1e-14
    )


def test_custom_prediction_route():
    app = engine.custom_routes(FastAPI())
    client = TestClient(app)
    pixels = [0.0] * 64
    response = client.post("/api/v1/predict", json={"pixels": pixels})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"digit", "probabilities", "activations"}
    assert len(body["probabilities"]) == 10
    assert len(body["activations"]) == 64
    assert (
        client.post("/api/v1/predict", json={"pixels": pixels[:-1]}).status_code == 422
    )
    assert (
        client.post(
            "/api/v1/predict", json={"pixels": pixels, "model": "unsupported"}
        ).status_code
        == 422
    )
