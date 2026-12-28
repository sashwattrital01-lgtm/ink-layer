# Ink Layer architecture

## Research question

How does a network turn individual pixels into a digit prediction?

The analytical core trains a NumPy multilayer classifier and a linear
softmax-regression comparator on an offline handwritten-digit dataset. The
included `docs/methods.md` records exact math, data provenance, API schema,
controls and limitations.

## Data flow

```mermaid
flowchart LR
  A[scikit-learn bundled digits] --> B[Stratified seeded split and EDA]
  B --> C[NumPy MLP and linear training]
  C --> D[Compact weights and held-out artifact]
  D --> E[engine.analyze controls and evidence]
  D --> F[POST /api/v1/predict inference]
  E --> G[Common service and reports]
  G --> H[Web application]
```

`python -m engine.build` deterministically rebuilds the EDA manifest, both
trained models, held-out predictions, confidence scores, activations and
training trajectories. The runtime reads this compact artifact only: analysis
and prediction do not download data or train models. The shared service and
web client remain outside this repository's scope.

## Modules

- `engine/train.py`: NumPy softmax, MLP and linear models, minibatch Adam and
  finite-difference gradient check.
- `engine/build.py`: offline dataset loading, stratified split, EDA, training,
  evaluation and artifact provenance.
- `engine/predict.py`: validated fixed artifact loading, analysis controls and
  FastAPI `custom_routes(app)`.
- `engine/catalog.py`: source metadata and UI control definitions.
- `tests/`: gradient, determinism, leakage, interface, controls and endpoint
  checks.
