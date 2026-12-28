# Ink Layer

## Research question

How does a network turn individual pixels into a digit prediction?

Implement NumPy-only manual multilayer neural classifier with backprop and gradient check on real MNIST or sklearn digits, no deep learning libraries. Include linear baseline, validation trajectory, held-out errors and confusion. POST /api/v1/predict {pixels} for flat grayscale input normalized 0 to 1 returns {digit,probabilities,activations} arrays with documented shape. Include labeled held-out example grids.

[Project brief](https://www.instagram.com/p/DdLCThUDwmb/) · Neural network from scratch · Nemotron

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.


## Integration checks

Use branch `feat/analytics`. Keep the trained demo compact, CPU only, offline, and quick. Set `[tool.uv] package = false`. If PyTorch is necessary use a CPU wheel index with uv. Test `uv run --locked python verify_analysis.py --core`. Default and neighboring settings must have evidence and chart points. Expose input dimensions and example held-out pixels in `extra` and document the exact schema. Document source citations, dependencies and data rights. Only use permitted evidence for distribution. Supply original code and validation. Do not edit outside this repository, build UI, edit service.py, or publish.

## Module log

Add analytical handoff here.

### Completed core implementation - 2026-12-28

- `engine/train.py`: deterministic NumPy MLP (`64 -> 64 ReLU -> 10 softmax`),
  Adam minibatch backprop, softmax-regression comparator and central-difference
  gradient check.
- `engine/build.py`: offline sklearn digits loader, EDA, stratified seeded
  split, model training, held-out evaluation and compact artifact writer.
- `engine/catalog.py`: source citation, methods and three functional controls.
- `engine/predict.py`: artifact-only analysis, metrics, 50-epoch chart,
  selected held-out evidence, confusion matrix, labeled 8x8 examples and
  `custom_routes(app)` for `POST /api/v1/predict`.
- `engine/__init__.py` exports `catalog()`, `analyze(params)` and
  `custom_routes(app)`. `engine/build_cli.py` was removed; the supported
  reproducible entry point is `python -m engine.build`.
- `artifacts/digits-model.npz` (239,812 bytes) includes both trained weights,
  held-out labels/pixels/predictions/activations, trajectories and disjoint
  train/test indices. `artifacts/manifest.json` records EDA statistics,
  provenance, split, settings and gradient-check results.
- `docs/methods.md` documents the equations, dataset URL and CC BY 4.0
  attribution, API request/response shapes, rebuild commands and limitations.
- Controls: `model` (`mlp`/`linear`), `confidence` (0.00-0.95 in 0.05 steps),
  and `reference_class` (`all` or digit string 0-9). Confidence selects
  accepted examples, class filters by actual label, and model changes
  predictions, metrics and chart series.
- Analysis response: exactly four finite-or-null metrics, a 50-point held-out
  accuracy trajectory, up to 60 flat example rows, note with exclusions/units,
  and `extra` with 8x8 input schema, 10x10 confusion counts and up to ten
  labeled 8x8 held-out pixel grids. No training/network access occurs at
  request time.
- Prediction request: `{"pixels": [64 finite values in [0,1]], "model":
  "mlp"|"linear"}` (`model` optional, default `mlp`); response has integer
  `digit`, ten ordered `probabilities`, and 64 hidden ReLU `activations` for
  MLP (empty list for linear). Invalid input returns HTTP 422.
- Data: scikit-learn's packaged 1,797-image 8x8 subset of UCI Optical
  Recognition of Handwritten Digits (dataset donated 1998; no time dimension,
  original source CC BY 4.0). SHA-256:
  `87ff0c9e40dc7e2c0e34e7257799c2e3f3aec1a016363bb11cad869ec428a826`.
  Stratified seed-42 split is 1,437 train / 360 held-out.
- Held-out accuracy on the full fixed split: MLP 97.778%, linear comparator
  96.667% (MLP +1.111 percentage points). At default confidence 0.50,
  selected MLP accuracy is 98.045% on 358/360 samples (99.444% coverage).
  Finite-difference gradient-check maximum relative error is 2.83e-10.
- Refresh: `uv sync --python 3.11`, then
  `uv run --locked python -m engine.build`. Build was repeated and all 22
  artifact arrays plus manifest matched exactly.
- Validation: 14 pytest tests pass; Ruff lint and format checks pass;
  `uv run --locked python verify_analysis.py --core` passes
  (default plus alternate model, confidence and reference class).
- Limitations: low-resolution educational data and fixed small holdout are not
  representative of arbitrary handwriting; softmax confidence is not
  calibrated. The common UI/service and full service endpoint integration
  remain lead-owned.

## Service integration

Verified f9bafe1 with the FastAPI service on 28 December 2026. The 27 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. The project-specific controls and results are in `Experience.tsx`. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 27 Python tests and 6 browser tests, including all 3 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
