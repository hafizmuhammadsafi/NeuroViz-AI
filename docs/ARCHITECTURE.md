# NeuroViz AI — Architecture

This document describes how the project is organised and how data moves through it. It is written
from the source code in this repository; file names refer to paths relative to the repository root.

## 1. Overview

NeuroViz AI is a three-lab teaching studio served by one small FastAPI application:

| Lab | Where the computation runs | Main files |
|---|---|---|
| ANN Explorer | In the browser (plain JavaScript) | `frontend/ann.html`, `frontend/assets/ann.js` |
| Digit Lab (MLP + mini CNN) | In the browser (plain JavaScript) | `frontend/digit.html`, `frontend/assets/digit.js`, `digit-cnn.js` |
| CNN Explorer (ResNet18) | On the server (PyTorch), results fetched by the browser | `frontend/cnn.html`, `frontend/assets/cnn.js`, `backend/app/**` |

There is no build step and no database. The FastAPI app also serves the static frontend, so one command
(`uvicorn app.main:app`) starts everything.

## 2. Component view

```mermaid
flowchart LR
    subgraph Browser
        IDX["index.html<br/>hero.js"]
        ANN["ann.html<br/>ann.js"]
        DIG["digit.html<br/>digit.js + digit-cnn.js"]
        CNN["cnn.html<br/>cnn.js"]
        THEME["theme.css / theme.js<br/>shared design system"]
    end

    subgraph FastAPI["FastAPI app (backend/app/main.py)"]
        STATIC["StaticFiles mount at /<br/>serves frontend/"]
        RCNN["routes/cnn.py<br/>/api/cnn/*"]
        RANN["routes/ann.py<br/>/api/ann/*"]
        subgraph Services
            ECNN["services/cnn_engine.py<br/>ResNet18, hooks, Grad-CAM"]
            DOCS["services/cnn_docs.py<br/>layer explanations"]
            EANN["services/ann_engine.py<br/>NumPy MLP and XOR demo"]
        end
        subgraph Utils
            VAL["utils/validation.py<br/>upload checks"]
            STORE["utils/trace_store.py<br/>in-memory traces"]
        end
    end

    TORCH[("PyTorch + torchvision<br/>ResNet18 ImageNet weights")]

    IDX --- STATIC
    ANN --- STATIC
    DIG --- STATIC
    CNN -- "fetch /api/cnn/..." --> RCNN
    RCNN --> VAL
    RCNN --> STORE
    RCNN --> ECNN
    ECNN --> DOCS
    ECNN --> TORCH
    RANN --> EANN
```

The ANN and Digit pages never call the API. `/api/ann/*` is an optional, tested REST interface over the
same maths as `ann.js`, provided for reuse and for testing the algorithm independently of the UI.

## 3. CNN Explorer request flow

One image triggers exactly one forward pass. Everything the user explores afterwards is read from the
stored trace, so what is shown is what the model actually computed.

```mermaid
sequenceDiagram
    actor U as User
    participant B as cnn.js (browser)
    participant R as routes/cnn.py
    participant V as validation.py
    participant E as cnn_engine.py
    participant S as trace_store.py

    B->>R: GET /api/cnn/model-info (page load)
    R->>E: model_info()
    E-->>B: 13 stages, parameters, explanations

    U->>B: choose image, press Run CNN
    B->>R: POST /api/cnn/predict (multipart file)
    R->>V: read_image(upload)
    V-->>R: validated PIL image (or 400)
    R->>E: run_trace(image)
    E->>E: preprocess, register forward hooks, one forward pass
    E-->>R: result (top-5, shapes, preprocessing) and captured tensors
    R->>S: put(tensors)
    S-->>R: trace_id
    R-->>B: result + trace_id

    loop explore the trace
        B->>R: GET /api/cnn/trace/{id}/layer/{lid}
        R->>S: get(id)
        R->>E: layer_detail(trace, lid)
        E-->>B: statistics and stage-specific extras
        B->>R: GET .../feature-map/{ch}
        E-->>B: PNG of one channel
    end

    B->>R: POST /api/cnn/gradcam
    R->>E: gradcam(trace, class)
    E-->>B: heat-map and crop as data URIs
```

## 4. Module responsibilities

| File | Responsibility |
|---|---|
| `backend/app/main.py` | Creates the app, mounts the two API routers, serves `frontend/` (static mount last). |
| `backend/app/routes/cnn.py` | HTTP layer for the CNN lab: input validation, error mapping (400/404/503), no model logic. |
| `backend/app/routes/ann.py` | HTTP layer for the ANN engine (`/trace`, `/train`, `/activation-functions`). |
| `backend/app/services/cnn_engine.py` | Loads ResNet18 once, preprocessing, forward hooks, per-layer statistics, feature-map PNGs, conv1 filters, Grad-CAM. |
| `backend/app/services/cnn_docs.py` | Static beginner explanations (purpose, plain-language text, maths, what is learned, analogy) for each stage. |
| `backend/app/services/ann_engine.py` | Seeded NumPy MLP forward trace and the XOR training demo with manual backpropagation. |
| `backend/app/utils/validation.py` | Upload checks: extension, 8 MB limit, real decode, JPEG/PNG only, max 8000 px per side, EXIF rotation. Never writes to disk. |
| `backend/app/utils/trace_store.py` | Thread-safe in-memory dictionary of traces: 15-minute expiry, at most 6 kept. |
| `backend/scripts/download_weights.py` | Optional: pre-downloads the ResNet18 weights (~45 MB). |
| `backend/tests/` | `test_api.py` (CNN flow, random weights), `test_ann.py`, `test_utils.py`. |
| `frontend/assets/theme.css`, `theme.js` | Shared look: navigation bar, footer, glass cards, animated background. |
| `frontend/assets/<page>.js / .css` | Page logic and styles, one set per lab (see section 6). |

## 5. Key design decisions

**One real forward pass, then replay.** `run_trace` registers forward hooks on `conv1, bn1, relu, maxpool,
layer1–4, avgpool, fc` and on every residual block, runs the model once under `torch.inference_mode()`, and
removes the hooks in a `finally` block. Outputs are cloned because ReLU and the residual addition work in
place. Animations and hover details in the browser replay this stored trace; the model is not run again.

**Thin transport, no raw tensors.** The browser receives statistics, small arrays (for example the 512
pooled features) and PNG images of selected channels, never full tensors.

**Bounded memory.** Traces hold large activations, so the store expires entries after 15 minutes and keeps
at most 6. Uploaded images are kept in memory only.

**Thread safety.** FastAPI runs the synchronous route functions in a thread pool. The model is loaded under
a lock and every forward or backward pass (inference and Grad-CAM) runs under a second lock, because hooks
temporarily modify the shared model.

**Defensive uploads.** Files are checked by extension, size (read at most limit + 1 bytes), actual image
decoding and format, and pixel dimensions before the model sees them.

**Testability.** `NEUROVIZ_WEIGHTS=random` makes the app build ResNet18 without downloading weights, so
the test-suite checks shapes, hooks and endpoints quickly and offline (it does not measure accuracy).
`tests/conftest.py` sets this variable for every test.

**Honest visualisation.** Illustrative elements are labelled as such (for example the 2×2 max-pool example
over a real 4×4 patch, while the model itself pools 3×3 with stride 2), and feature maps are min-max scaled
per map for display only.

## 6. Frontend structure

Each page is a thin HTML shell that loads the shared theme and its own assets:

```
index.html  -> assets/theme.css, index.css, theme.js, hero.js
ann.html    -> assets/ann.css,   theme.css, ann.js,   theme.js
digit.html  -> assets/digit.css, theme.css, digit.js, digit-cnn.js, theme.js
cnn.html    -> assets/cnn.css,   theme.css, cnn.js,   theme.js
```

The scripts are classic (non-module) scripts that share one global scope per page, which keeps the
inline `onclick` handlers in the HTML working without a build tool. Every JavaScript file starts with a
header comment listing its sections, and each top-level function has a one-line comment.

## 7. Data flow in the browser-only labs

**ANN Explorer.** User edits the architecture (inputs, hidden layers, output type) → `arch()` builds the
network (`init`), a random 120-sample dataset (`mkds`) and redraws → forward steps use `fwd`; training runs
`epoch()` in a `requestAnimationFrame` loop with mini-batches of 8 using `bwd` for backpropagation → views
(`diagram`, `learn`, `inspect`, `pred`, `trainV`) re-render from the current state.

**Digit Lab.** A 5×7 glyph set is resampled to the chosen grid; a small network (input → 10 → 8 → 10) is
trained on noisy glyphs (`train`) with a fixed validation set; the nine-step walkthrough (`go`) shows the
forward pass, loss, backpropagation and one gradient-descent update for the drawn image. The mini CNN lab
(`digit-cnn.js`) applies fixed 3×3 filters, ReLU and 2×2 max-pooling twice to any uploaded image.

## 8. Extending the project

* New CNN stage details: add the stage id to `STAGES`/`layer_meta` and an entry to `LAYER_DOCS`.
* Another model: swap the `models.resnet18` calls in `cnn_engine.py`; the route layer does not change.
* New activation function: add it to `ACTIVATIONS`/`activate`/`derivative` (`ann_engine.py`) and to `AF`/`AI` in `ann.js`.
