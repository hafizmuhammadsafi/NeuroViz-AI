# Changelog — NeuroViz AI

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.2.0] — 2026-12-19  (final submission)

### Added
- `docs/ARCHITECTURE.md`: system architecture, request flows, module responsibilities and design decisions.
- Tests for the NumPy ANN engine and its REST routes (`tests/test_ann.py`) and for upload validation and the
  trace store (`tests/test_utils.py`); both run without PyTorch.
- `backend/pytest.ini` and `tests/conftest.py`, so a plain `pytest -q` from `backend/` works (it previously
  failed with `ModuleNotFoundError: No module named 'app'`) and tests never download model weights.
- The existing ANN router is now mounted at `/api/ann` (`/trace`, `/train`, `/activation-functions`) as an
  optional REST API over the same logic the ANN Explorer runs in the browser. The pages do not depend on it.

### Changed
- Frontend modularised: the inline CSS and JavaScript of every page moved into `frontend/assets/`
  (`ann.js`, `digit.js`, `digit-cnn.js`, `cnn.js`, `hero.js` and one `.css` per page), formatted, and given
  section comments. Page behaviour is unchanged.
- `ann_engine.py` and `routes/ann.py` rewritten for readability with docstrings and comments (identical
  numerical output); docstrings added to `cnn_engine.py` and `routes/cnn.py`.
- README rewritten: correct paths and clone step, launcher scripts, structure, full API table, tests and
  an up-to-date limitations section.
- `requirements-dev.txt` now includes the runtime requirements; launcher scripts pin port 8000 and the
  Windows script falls back to `python` when the `py` launcher is missing.
- Digit Lab: page title now matches the other pages, and the CNN-lab note no longer refers to an earlier
  version of the project.
- API version is reported as 1.2.0.

### Removed
- `frontend/app.js` and `frontend/style.css`: leftovers of the first dashboard design, referenced by no page.

### Fixed
- README commands used `NeuroViz_AI/` (underscore) instead of the real folder name `NeuroViz-AI/`.

## [1.1.0] — 2026-12-01

### Added
- Interactive MLP architecture visualization.
- Neuron and connection visualization.
- Layer execution controls.
- CNN architecture stage visualization.
- Interactive layer inspection.
- Improved visual presentation.

### Improved
- ANN forward trace presentation.
- CNN visualization workflow.
- Project interface and usability.

## [1.0.0] — 2026-11-30

### Added
- Initial NeuroViz AI project.
- ANN Explorer.
- ANN forward propagation.
- ANN training demonstration.
- Activation function explorer.
- CNN image classification module.
- Pretrained ResNet18 integration.
- CNN layer trace.
- Feature map visualization.
- Initial README and setup instructions.
