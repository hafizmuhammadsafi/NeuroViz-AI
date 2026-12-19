# NeuroViz AI — Interactive Neural Network Learning and Visualization Studio

Semester project for *Artificial Neural Networks & Deep Learning* (BS Artificial Intelligence).

NeuroViz AI is a browser-based studio for *seeing* how neural networks work. You can build and train a small
network, draw digits and follow them through a glowing network, and upload your own photo to a **real
pretrained ResNet18** to watch its feature maps, layer-by-layer shapes, top-5 prediction and Grad-CAM.
Every number shown comes from a real computation; nothing is a staged animation.

**Team**

| Name | Roll no. | Role | Responsibilities |
|---|---|---|---|
| M Safiullah | F24607079 | Backend & deep learning | FastAPI service, ResNet18 inference pipeline, forward-hook tracing, Grad-CAM, NumPy ANN engine, upload validation |
| Arbab Naqeeb | F24607056 | Frontend & visualization | ANN Explorer, Digit Lab and CNN Explorer pages, shared design system, interactive diagrams |
| Awais Sabir | F24607100 | Testing, documentation & project management | pytest suite, README, architecture document, changelog, Git repository, final report |

Course instructor: Syed Qasim Safeer Gardezi

**Documentation:** [Architecture](docs/ARCHITECTURE.md) · [Project notes](docs/PROJECT_NOTES.md) · [Changelog](CHANGELOG.md)

| Module | What it does | Needs backend? |
|---|---|---|
| **ANN Explorer** (`/ann.html`) | Custom named inputs, hidden layers, activations; step-by-step forward propagation; activation-function graphs; training with loss/accuracy curves; backprop inspector; prediction. Dark "glowing network" view: cyan = positive weight, orange = negative, white brightness = activation. **Hover** any neuron (z, bias, a, strongest terms) or connection (w, x, w·x). | No |
| **Digit Visualizer** (`/digit.html`) | Draw a digit on a grid of any size (4–16); forward pass, loss, backprop, weight update, same glowing style, hover on neurons; small CNN lab with fixed filters | No |
| **CNN Explorer** (`/cnn.html`) | Upload a JPG/PNG to a **real pretrained ResNet18**. A **network view** (input with kernel marker, stacked feature-map volumes, flatten strip, fully-connected links, softmax outputs) is built from **your image's own activations**. **Hover** any feature map, the kernel, a flatten cell, a connection or an output to see its values and details (including the real learned 7x7 conv1 filter). Also: preprocessing steps, 13-stage execution replay, layer inspector, feature-map explorer, top-5, Grad-CAM. | Yes |

## Design system
All pages share `frontend/assets/theme.css` and `frontend/assets/theme.js`: dark glass-morphism cards, aurora gradients, an animated neural-network canvas background, a sticky navigation bar, gradient buttons, a landing page with an animated hero network, and a footer. To restyle the whole site, edit the CSS variables at the top of `theme.css`. Animations are disabled automatically for users who prefer reduced motion. Google Fonts (Inter, JetBrains Mono) load when online; system fonts are the fallback.

## 1. Requirements
Python 3.10+, about 1 GB free disk, internet on the first run (ResNet18 weights, ~45 MB, are downloaded once and cached by torchvision). No GPU needed.

## 2. Get the code
```bash
git clone https://github.com/hafizmuhammadsafi/NeuroViz-AI.git
cd NeuroViz-AI
```

## 3. Install and run

### Option A — one step (launcher script)
Creates a virtual environment on the first run, installs the requirements and starts the server.
```bash
# Linux / macOS
bash run_linux.sh
# Windows: double-click run_windows.bat, or run it from a terminal
run_windows.bat
```

### Option B — manual
```bash
cd backend
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
# optional, smaller CPU-only PyTorch (run this BEFORE the next line):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_weights.py      # optional: pre-download the weights
uvicorn app.main:app --reload --port 8000
```
Open http://localhost:8000 . The ANN and Digit pages also work by opening their HTML files directly; the CNN page needs the server because it calls `/api/cnn/...`.

## 4. Tests
```bash
cd backend
pip install -r requirements-dev.txt     # includes the runtime requirements
pytest -q
```
Tests use random weights (`NEUROVIZ_WEIGHTS=random`, set automatically by `tests/conftest.py`, no download). They check shapes, hooks, endpoints, validation, filters and Grad-CAM, not accuracy.

| Test file | Covers | Needs PyTorch? |
|---|---|---|
| `tests/test_api.py` | full CNN flow: predict, layers, feature maps, Grad-CAM, filters, error cases | yes |
| `tests/test_ann.py` | NumPy ANN engine (activations, seeded trace, XOR training) and `/api/ann` routes | no |
| `tests/test_utils.py` | upload validation and the in-memory trace store (expiry, size limit) | no |

## 5. Using the CNN network view
1. Drop an image and press **Run CNN**. The model runs once; the trace is kept in memory (15 min).
2. The **Network view** appears: each coloured stack is one stage and shows the 5 most active real feature maps *of your image*. Different images give different stacks, flatten strip and output links.
3. **Hover** (all values are real):
   * input image or the yellow kernel marker (marker is enlarged; shows the conv1 filter of the most active channel);
   * a feature map: layer, shape, min/max/mean, a large view, and for Conv+ReLU / Max-pool stacks the **learned 7x7 filter** that produced it with its red-channel weights;
   * a flatten cell: the pooled value and the layer-4 map it was averaged from;
   * a fully-connected line: feature value x weight = contribution (8 strongest of 512 features drawn);
   * an output neuron: logit and softmax score.
4. Use **Play / Next / Prev** to replay the stages; stack borders turn blue (processing) then green (completed). Click any stage in the strip for the full layer inspector.

## 6. Project structure
```
NeuroViz-AI/
├── README.md, CHANGELOG.md, .gitignore
├── run_linux.sh, run_windows.bat          one-step launchers
├── docs/
│   ├── ARCHITECTURE.md                    components, request flow, design decisions (Mermaid diagrams)
│   └── PROJECT_NOTES.md                   educational boundaries, presentation outline
├── backend/
│   ├── requirements.txt, requirements-dev.txt, pytest.ini
│   ├── app/
│   │   ├── main.py                        FastAPI app + static frontend
│   │   ├── routes/cnn.py                  /api/cnn endpoints
│   │   ├── routes/ann.py                  /api/ann endpoints (optional REST API over the NumPy ANN engine)
│   │   ├── services/cnn_engine.py         ResNet18 load, preprocessing, forward-hook trace, feature maps, filters, Grad-CAM
│   │   ├── services/cnn_docs.py           predefined layer explanations (no external LLM)
│   │   ├── services/ann_engine.py         seeded NumPy MLP forward trace + XOR training demo
│   │   ├── utils/validation.py            upload validation (type, size, real decode, dimensions)
│   │   └── utils/trace_store.py           in-memory traces, 15 min expiry, max 6
│   ├── scripts/download_weights.py        optional weight pre-download
│   └── tests/                             test_api.py, test_ann.py, test_utils.py, conftest.py
└── frontend/                              plain HTML/CSS/JS, no build step
    ├── index.html, ann.html, digit.html, cnn.html
    └── assets/
        ├── theme.css, theme.js            shared design system
        ├── ann.js / ann.css               ANN Explorer
        ├── digit.js, digit-cnn.js / digit.css    Digit Lab (MLP trainer, mini CNN lab)
        ├── cnn.js / cnn.css               CNN Explorer
        └── hero.js / index.css            landing page
```

## 7. API
Interactive documentation is available at http://localhost:8000/docs while the server runs.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/cnn/model-info` | architecture, parameters, explanations (no weights needed) |
| POST | `/api/cnn/predict` | upload image, one real forward pass; returns top-5, shapes, preprocessing, `trace_id` |
| GET | `/api/cnn/trace/{id}/layer/{layer}` | stats, shapes, per-layer extras (flatten vector, fc edges, blocks...) |
| GET | `/api/cnn/trace/{id}/layer/{layer}/feature-map/{ch}?size=&cmap=` | one channel as PNG |
| GET | `/api/cnn/conv1-filter/{ch}` | one learned 7x7x3 filter (image + numbers) |
| POST | `/api/cnn/gradcam` | `{trace_id, class_index?}` returns heatmap |
| POST | `/api/ann/trace` | `{inputs, sizes, activation, seed}` forward trace of a seeded MLP |
| POST | `/api/ann/train` | `{epochs, learning_rate, activation}` trains the 2-8-1 XOR demo, returns loss history |
| GET | `/api/ann/activation-functions` | catalogue of the activation functions |

The ANN and Digit pages compute everything in the browser and do not use the `/api/ann` endpoints; those are a tested reference API for the same maths.

## 8. How the CNN visualization stays honest
* One forward pass with `register_forward_hook` on `conv1, bn1, relu, maxpool, layer1-4, avgpool, fc`, plus hooks inside every residual block. Outputs are cloned because ReLU and the residual add work in place.
* Animation and hovering replay the stored trace; the model is not re-run.
* Only selected channels are rendered as PNG; raw tensors are never sent to the browser.
* Stacks show the 5 most active maps per stage (not all channels); the feature-map explorer lists all.
* The kernel marker is drawn larger than true scale. The fully-connected view draws the 8 strongest of 512 features and the top-5 of 1000 classes.
* The max-pooling example (2x2 over a real 4x4 patch) is labelled illustrative; the model uses 3x3, stride 2.
* Feature maps are min-max scaled per map for display only.
* ResNet18 knows only 1000 ImageNet classes. Softmax scores are not guaranteed calibrated probabilities. Grad-CAM is a visual hint, not proof of reasoning.

## 9. Troubleshooting
* **"Could not run the model" (503):** check internet on first run, or run `python scripts/download_weights.py`; read the terminal log.
* **Blank CNN page / "Could not load model info":** you opened `cnn.html` as a file. Use http://localhost:8000/cnn.html.
* **Slow first prediction:** weight download plus model load; later runs take about a second on CPU.
* **Tooltips lag on slow machines:** the first hover on a map fetches its filter; later hovers are cached.
* **FastAPI `pattern` error:** run `pip install -U fastapi pydantic`.
* **`ModuleNotFoundError: No module named 'app'` when testing:** run `pytest` from inside the `backend/` folder (that is where `pytest.ini` lives).
* **`run_linux.sh: Permission denied`:** start it with `bash run_linux.sh`, or `chmod +x run_linux.sh` once.
* **Port 8000 already in use:** change `--port 8000` to another port and open that port instead.

## 10. Limitations / future work
* Plain HTML/JS frontend (no React/TypeScript build); the page scripts share one global scope per page.
* The ANN Explorer and Digit Lab run client-side; the `/api/ann` endpoints are an optional reference API, not used by the pages.
* Hover shows the real learned filter for conv1-derived stacks only; deeper 3x3 filters are described but not drawn individually.
* The residual blocks are summarised per stage (with real per-block measurements) rather than drawn layer by layer.
* The CNN Explorer uses one fixed model (ResNet18, 1000 ImageNet classes) and keeps traces in memory only, so they are lost when the server restarts or after 15 minutes.
* Future work: a browser-side training dashboard for the CNN lab, an expanded residual-block graph, more pretrained models.
