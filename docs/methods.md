# Methods and reproducibility

## Data

The model uses the 1,797-image handwritten digit sample bundled with
`sklearn.datasets.load_digits`, derived from the [UCI Optical Recognition of
Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).
Each 8x8 grayscale image has integer pixel values from 0 through 16 and one
label from 0 through 9. There is no time dimension. The upstream dataset was
donated in 1998 and is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite E. Alpaydin and
C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning
Repository, 1998, DOI [10.24432/C50P49](https://doi.org/10.24432/C50P49).
Scikit-learn supplies this compact subset in its package, so neither the build
nor application downloads data. `artifacts/manifest.json` records its
SHA-256 fingerprint, class counts, pixel min/max/mean and nonzero fraction,
split and training configuration. `engine.build` is the reproducible EDA,
split, fit, evaluation and artifact-generation script.

## Split and models

Pixels are flattened to 64 features and divided by 16, mapping inputs to
[0, 1]. `train_test_split` makes a stratified 80/20 split using seed 42;
training uses 1,437 samples and the fixed held-out evaluation uses 360. The
held-out set is not used for gradient updates or model selection.

For input matrix `X`, the MLP computes

```text
Z1 = X W1 + b1
A1 = max(0, Z1)
Z2 = A1 W2 + b2
P  = softmax(Z2)
L  = -mean(log(P[i, y[i]]))
```

Weights use He-normal initialization for ReLU and seed 42. For a minibatch of
size `m`, backpropagation starts with
`dZ2 = (P - one_hot(y)) / m`, then computes
`dW2 = A1.T @ dZ2`, `db2 = sum(dZ2)`,
`dZ1 = (dZ2 @ W2.T) * (Z1 > 0)`,
`dW1 = X.T @ dZ1`, and `db1 = sum(dZ1)`. Minibatches are shuffled with seed
43 and updated by Adam (beta1 0.9, beta2 0.999, epsilon 1e-8), learning rate
0.01, batch size 64, for 50 epochs. The comparator is a linear softmax
classifier, trained with the same split, minibatch order, optimizer and
training duration. `engine.train.gradient_check()` checks every parameter on a
small smooth fixture against central differences with epsilon 1e-5.

## Build and run

From this directory, with Python 3.11 and `uv`:

```powershell
uv sync --python 3.11
uv run --locked python -m engine.build
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The build is offline and regenerates the compact
`artifacts/digits-model.npz` inference/evaluation artifact and its
`artifacts/manifest.json` provenance. Runtime analysis and predictions load
those derived arrays and weights; they do not train, access the network, or
read raw user data. NumPy, scikit-learn, FastAPI, Uvicorn, httpx, and ReportLab
are runtime dependencies; pytest and Ruff are development dependencies. The
environment is pinned by `uv.lock`.

## Analysis and controls

`engine.catalog()` describes three controls:

- `model`: `mlp` or `linear`; selects the evaluated predictor and chart focus.
- `confidence`: 0 through 0.95 in increments of 0.05; evaluates only samples
  for which the selected model's maximum softmax probability meets the
  threshold.
- `reference_class`: `all` or a digit string; filters the evaluation by the
  held-out **actual** label.

Analysis reports exactly four metrics: selected-model accuracy, comparator
accuracy on the same selected examples, the difference in percentage points,
and confidence coverage among examples matching the reference class. Accuracy
is undefined (`null`) if the controls select no samples. The chart contains
the 50-epoch held-out accuracy trajectory for both classifiers, in percent.
Rows prioritize selected held-out errors, followed by correct examples, up to
60 total; `sample_index` is the row position in the held-out split.
`extra.confusion_matrix` is a 10x10 actual-by-predicted count matrix
over the selected sample set. `extra.examples` contains up to 10 labeled
held-out 8x8 pixel grids, actual/predicted digits and confidence. All
probabilities, pixel grids and metric values are finite JSON values.

## Prediction endpoint

Call `engine.custom_routes(app)` to attach `POST /api/v1/predict`. The request
is `{"pixels": [64 finite numbers from 0 to 1]}`; optional `"model"` is
`"mlp"` (default) or `"linear"`. Invalid shape, range or model receives HTTP
422. The response is
`{"digit": integer, "probabilities": [10 numbers], "activations": [...]}`.
For the MLP, activations contains 64 values from its hidden ReLU layer; for the
linear model it is an empty array. Probabilities are ordered by digit 0 to 9
and sum to one. The endpoint loads the committed trained weights and performs
inference only.

## Limitations

This is a compact teaching demonstration, not production handwriting
recognition. The 8x8 digits are low resolution, the fixed stratified split is
small, and reported performance should not be generalized to arbitrary
handwriting or camera input. Softmax confidence is not calibrated uncertainty.
The confidence control is selective evaluation, not a rejection-class
classifier. The hidden representation shows ReLU activations, not a causal
explanation of the prediction.
