"""Offline analysis and prediction from the committed trained artifact."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .train import softmax

ARTIFACT_PATH = (
    Path(__file__).resolve().parent.parent / "artifacts" / "digits-model.npz"
)
VALID_MODELS = {"mlp", "linear"}
MAX_ROWS = 60
MAX_EXAMPLES = 10


@lru_cache(maxsize=1)
def _artifact() -> dict[str, np.ndarray]:
    if not ARTIFACT_PATH.is_file():
        raise RuntimeError(
            "The trained digits artifact is missing. Rebuild it with "
            "`uv run --locked python -m engine.build`."
        )
    with np.load(ARTIFACT_PATH, allow_pickle=False) as stored:
        return {key: stored[key].copy() for key in stored.files}


def _probabilities(inputs: np.ndarray, model: str) -> tuple[np.ndarray, np.ndarray]:
    artifact = _artifact()
    if model == "mlp":
        hidden = np.maximum(inputs @ artifact["mlp_W1"] + artifact["mlp_b1"], 0.0)
        probabilities = softmax(hidden @ artifact["mlp_W2"] + artifact["mlp_b2"])
        return probabilities, hidden
    probabilities = softmax(inputs @ artifact["linear_W"] + artifact["linear_b"])
    return probabilities, np.empty((inputs.shape[0], 0), dtype=np.float64)


def predict_pixels(pixels, model: str = "mlp") -> dict:
    """Predict one flat 64-pixel grayscale sample normalized to [0, 1]."""
    if not isinstance(model, str) or model not in VALID_MODELS:
        raise ValueError(f"model must be one of {sorted(VALID_MODELS)}.")
    try:
        raw_values = np.asarray(pixels)
    except (TypeError, ValueError) as exc:
        raise ValueError("pixels must be a flat array of 64 finite numbers.") from exc
    if not np.issubdtype(raw_values.dtype, np.number):
        raise ValueError("pixels must contain numbers, not strings or booleans.")
    values = raw_values.astype(np.float64)
    if values.ndim != 1 or values.size != 64:
        raise ValueError("pixels must be a flat array of exactly 64 values.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("pixels must contain finite values in the range [0, 1].")
    probabilities, activations = _probabilities(values.reshape(1, 64), model)
    return {
        "digit": int(np.argmax(probabilities[0])),
        "probabilities": probabilities[0].astype(float).tolist(),
        "activations": activations[0].astype(float).tolist(),
    }


def _normalize_params(params: dict) -> tuple[str, float, str]:
    if not isinstance(params, dict):
        raise ValueError("params must be a dict.")  # noqa: TRY004
    unknown = set(params) - {"model", "confidence", "reference_class"}
    if unknown:
        raise ValueError(f"Unknown control(s): {', '.join(sorted(unknown))}.")

    model = params.get("model", "mlp")
    if not isinstance(model, str) or model not in VALID_MODELS:
        raise ValueError("model must be 'mlp' or 'linear'.")

    confidence = params.get("confidence", 0.5)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number from 0 to 0.95.")  # noqa: TRY004
    confidence = float(confidence)
    if not np.isfinite(confidence) or not 0.0 <= confidence <= 0.95:
        raise ValueError("confidence must be a number from 0 to 0.95.")
    if not np.isclose(confidence / 0.05, round(confidence / 0.05), atol=1e-8):
        raise ValueError("confidence must use increments of 0.05.")

    reference_class = params.get("reference_class", "all")
    if not isinstance(reference_class, str) or reference_class not in {
        "all",
        *(str(digit) for digit in range(10)),
    }:
        raise ValueError(
            "reference_class must be 'all' or a digit string from '0' to '9'."
        )
    return model, confidence, reference_class


def analyze(params: dict) -> dict:
    """Return held-out metrics and evidence without fitting or network access."""
    model, threshold, reference_class = _normalize_params(params)
    data = _artifact()
    labels = data["test_labels"].astype(np.int64)
    selected_probabilities = data[f"{model}_probabilities"].astype(np.float64)
    other_model = "linear" if model == "mlp" else "mlp"
    comparator_probabilities = data[f"{other_model}_probabilities"].astype(np.float64)
    selected_predictions = np.argmax(selected_probabilities, axis=1)
    comparator_predictions = np.argmax(comparator_probabilities, axis=1)
    selected_confidence = np.max(selected_probabilities, axis=1)

    reference_mask = (
        np.ones(labels.size, dtype=bool)
        if reference_class == "all"
        else labels == int(reference_class)
    )
    accepted_mask = reference_mask & (selected_confidence >= threshold)
    accepted_indices = np.flatnonzero(accepted_mask)
    reference_indices = np.flatnonzero(reference_mask)
    accepted_count = int(accepted_indices.size)

    selected_accuracy = (
        float(np.mean(selected_predictions[accepted_mask] == labels[accepted_mask]))
        if accepted_count
        else None
    )
    comparator_accuracy = (
        float(np.mean(comparator_predictions[accepted_mask] == labels[accepted_mask]))
        if accepted_count
        else None
    )
    delta = (
        100.0 * (selected_accuracy - comparator_accuracy) if accepted_count else None
    )
    coverage = (
        100.0 * accepted_count / int(reference_indices.size)
        if reference_indices.size
        else 0.0
    )

    def percentage(value):
        return None if value is None else 100.0 * value

    metrics = [
        {
            "label": f"{model}_accuracy",
            "value": percentage(selected_accuracy),
            "unit": "%",
            "detail": (
                f"{model.upper()} accuracy among {accepted_count} held-out samples "
                f"meeting confidence >= {threshold:.2f}."
            ),
        },
        {
            "label": f"{other_model}_accuracy",
            "value": percentage(comparator_accuracy),
            "unit": "%",
            "detail": (
                f"{other_model.upper()} accuracy on the identical selected sample set."
            ),
        },
        {
            "label": "accuracy_difference",
            "value": delta,
            "unit": "percentage points",
            "detail": f"{model.upper()} minus {other_model.upper()} on selected samples.",
        },
        {
            "label": "confidence_coverage",
            "value": coverage,
            "unit": "%",
            "detail": (
                f"{accepted_count} of {reference_indices.size} matching held-out "
                "samples meet the confidence threshold."
            ),
        },
    ]

    selected_trajectory = data[f"{model}_validation_accuracy"]
    comparator_trajectory = data[f"{other_model}_validation_accuracy"]
    chart = {
        "title": "Held-out accuracy by training epoch",
        "unit": "%",
        "a": model.upper(),
        "b": other_model.upper(),
        "points": [
            {
                "x": f"epoch {epoch + 1}",
                "a": float(100.0 * selected_trajectory[epoch]),
                "b": float(100.0 * comparator_trajectory[epoch]),
            }
            for epoch in range(selected_trajectory.size)
        ],
    }

    is_error = selected_predictions != labels
    error_indices = [i for i in accepted_indices if is_error[i]]
    correct_indices = [i for i in accepted_indices if not is_error[i]]
    display_indices = (error_indices + correct_indices)[:MAX_ROWS]
    rows = [
        {
            "sample_index": int(index),
            "actual_digit": int(labels[index]),
            "predicted_digit": int(selected_predictions[index]),
            "confidence": float(selected_confidence[index]),
            "correct": bool(not is_error[index]),
        }
        for index in display_indices
    ]

    confusion = np.zeros((10, 10), dtype=np.int64)
    for index in accepted_indices:
        confusion[labels[index], selected_predictions[index]] += 1

    example_indices = accepted_indices
    if example_indices.size > MAX_EXAMPLES:
        positions = np.linspace(
            0, example_indices.size - 1, num=MAX_EXAMPLES, dtype=np.int64
        )
        example_indices = example_indices[positions]
    examples = [
        {
            "sample_index": int(index),
            "actual_digit": int(labels[index]),
            "predicted_digit": int(selected_predictions[index]),
            "confidence": float(selected_confidence[index]),
            "pixels": data["test_pixels"][index].reshape(8, 8).astype(float).tolist(),
        }
        for index in example_indices
    ]
    note = (
        f"Held-out evaluation for actual class {reference_class}; "
        f"{reference_indices.size - accepted_count} matching samples below "
        f"confidence {threshold:.2f} were excluded. Other actual classes are "
        "excluded by the class filter. Metrics and chart accuracy use percent."
    )
    if reference_class == "all" and accepted_count == reference_indices.size:
        note = (
            "Held-out split only; no samples were excluded. "
            "Metrics and chart accuracy use percent."
        )
    if accepted_count == 0:
        note += " No held-out samples match these controls; accuracy is undefined."

    return {
        "metrics": metrics,
        "chart": chart,
        "rows": rows,
        "note": note,
        "extra": {
            "input_shape": [8, 8],
            "input_dim": 64,
            "pixel_range": [0.0, 1.0],
            "model": model,
            "comparator": other_model,
            "hidden_dim": 64 if model == "mlp" else 0,
            "training_samples": int(data["training_samples"]),
            "heldout_samples": int(labels.size),
            "selected_samples": accepted_count,
            "reference_class": reference_class,
            "confidence_threshold": threshold,
            "confusion_labels": list(range(10)),
            "confusion_matrix": confusion.tolist(),
            "examples": examples,
            "artifact": "artifacts/digits-model.npz",
        },
    }


def custom_routes(app):
    """Attach POST /api/v1/predict to a FastAPI application."""
    from fastapi import HTTPException, Request

    @app.post("/api/v1/predict")
    async def predict_endpoint(request: Request):
        try:
            payload = await request.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail="Request body must be JSON."
            ) from exc
        if not isinstance(payload, dict) or set(payload) - {"pixels", "model"}:
            raise HTTPException(
                status_code=422,
                detail="Expected only pixels and optional model fields.",
            )
        if "pixels" not in payload:
            raise HTTPException(status_code=422, detail="pixels is required.")
        model = payload.get("model", "mlp")
        try:
            return predict_pixels(payload["pixels"], model=model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
