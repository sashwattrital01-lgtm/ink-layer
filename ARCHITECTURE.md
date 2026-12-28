# Ink Layer architecture

## Research question

How does a network turn individual pixels into a digit prediction?

Implement NumPy-only manual multilayer neural classifier with backprop and gradient check on real MNIST or sklearn digits, no deep learning libraries. Include linear baseline, validation trajectory, held-out errors and confusion. POST /api/v1/predict {pixels} for flat grayscale input normalized 0 to 1 returns {digit,probabilities,activations} arrays with documented shape. Include labeled held-out example grids.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
