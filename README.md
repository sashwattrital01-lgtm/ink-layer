# Ink Layer

**Neural network from scratch · How does a network turn individual pixels into a digit prediction?**

This digit lab exposes the calculations between a handwritten stroke and a class score. Try small edits to the same input, then compare those examples with a separate test set.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Ink Layer dashboard showing inside a digit classifier for the default scenario](docs/desktop.png)

## What the default run shows

The manually trained network reached 98.04% on the held-out digits and the linear classifier reached 97.21%. That small difference concerns the test collection. Freehand drawings can have a different scale or alignment.

| Measure | Result |
| --- | ---: |
| mlp_accuracy | 98.0447% |
| linear_accuracy | 97.2067% |
| accuracy_difference | 0.838 percentage points |
| confidence_coverage | 99.4444% |

`model=mlp` · `confidence=0.5` · `reference_class=all`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/ink-layer.git
cd ink-layer
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t ink-layer .
docker run --rm -p 127.0.0.1:8000:8000 ink-layer
```

## Method and scope

The network processes 64 normalized intensities through a hidden ReLU layer and ten output scores. Manual backpropagation is checked against numerical derivatives. A softmax score is a model output and should not be interpreted as a calibrated probability.

**Data** · [UCI Optical Recognition of Handwritten Digits, 1,797 labeled 8x8 grayscale images; no temporal dimension.](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

Draw a digit or choose a held-out example and inspect how the prediction changes when you erase a stroke.

The manually trained network reached 98.04% on the held-out digits and the linear classifier reached 97.21%. That small difference concerns the test collection. Freehand drawings can have a different scale or alignment.

The network processes 64 normalized intensities through a hidden ReLU layer and ten output scores. Manual backpropagation is checked against numerical derivatives. A softmax score is a model output and should not be interpreted as a calibrated probability.

## How the pieces connect

```mermaid
flowchart LR
    A["Handwritten digits"] --> B["Validate and prepare"]
    B --> C["Inside a digit classifier"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **27 Python tests** and **6 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
