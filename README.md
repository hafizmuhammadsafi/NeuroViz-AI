# NeuroViz AI — Interactive Neural Network Learning and Visualization Studio

**Course:** Artificial Neural Networks & Deep Learning (ANN & DL)  
**Level:** BS Artificial Intelligence, 5th semester  
**Version:** 1.0.0

NeuroViz AI is an educational local web application that helps students explore ANN computations, a small backpropagation training example, activation functions, and major-stage activation outputs from pretrained ResNet18.

## Included modules

- **Dashboard:** overview and module shortcuts.
- **ANN forward trace:** configure layer sizes, input vector, activation and seed; inspect the weighted sums and outputs of each layer.
- **XOR training demo:** a small NumPy multilayer perceptron trained with backpropagation. Shows predictions and a loss curve.
- **Activation lab:** compare sigmoid, ReLU, tanh and Leaky ReLU as the input changes.
- **CNN explorer:** upload a PNG/JPEG, run pretrained ResNet18, see top-5 ImageNet predictions and major stage tensor shapes.
- **Feature map inspection:** request actual activation channels from spatial ResNet stages and view their display-normalized maps.

> **CNN setup note:** PyTorch and torchvision are optional dependencies. If they are unavailable, the web app and ANN modules still run; the CNN status endpoint will report the import issue. The first successful CNN run may download pretrained model weights.

## Requirements

- Python 3.10+ recommended
- pip
- Internet connection for installing dependencies and first-time ResNet18 pretrained weights download
- CPU is supported; GPU is not required
- A modern browser

## Setup and launch

### Linux / macOS

From the project directory:

```bash
cd NeuroViz_AI/backend

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

python -m uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000**.

### Windows PowerShell

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload
```

If PowerShell blocks activation, you can activate for the current terminal session with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Optional: install PyTorch/torchvision separately

The versions and install command for PyTorch depend on OS, Python version, and GPU. If the bundled requirements install fails on torch/torchvision, install the matching build from the official PyTorch installation selector, then run:

```bash
pip install fastapi uvicorn numpy pillow matplotlib python-multipart
```

Check CNN availability at `http://127.0.0.1:8000/api/cnn/status`.

## Use the modules

### ANN Explorer

1. Open the ANN Explorer.
2. Configure layer sizes as comma-separated integers, for example `2,4,2`.
3. Enter exactly as many input values as the first layer size, e.g. `0.4,0.8`.
4. Select a hidden activation and seed.
5. Trace the forward pass. Layer weights and biases are initialized deterministically from the seed for reproducibility.

The final layer is linear in this trace and the displayed softmax distribution is calculated from its logits.

### XOR training

The training demo uses four XOR samples and a small network `2 → 8 → 1`. It trains with mean-squared-error and gradient descent, and reports final predictions and the loss curve. This is separate from the configurable forward trace.

### Activation Lab

Move the slider to see the numeric values for sigmoid, ReLU, tanh and Leaky ReLU. The graph plots these functions over a range of inputs.

### CNN Explorer

1. Select or drag a PNG/JPEG image (8 MB maximum).
2. Run CNN inference.
3. Inspect the top-5 ImageNet predictions.
4. Select a spatial stage and request a channel activation map.

The model is ResNet18 pretrained on ImageNet-1K. It can only classify within its trained classes; it does not recognize arbitrary categories. Softmax scores are not necessarily calibrated confidence estimates. The feature-map visualization rescales values for display only.

## API endpoints

- `GET /api/health`
- `POST /api/ann/trace`
- `POST /api/ann/train`
- `GET /api/ann/activation-functions`
- `GET /api/cnn/status`
- `GET /api/cnn/model-info`
- `POST /api/cnn/predict` (multipart upload, field name `file`)
- `GET /api/cnn/trace/{trace_id}/feature-map/{layer}/{channel}`

Swagger API documentation is available at `http://127.0.0.1:8000/docs`.

## Project structure

```text
NeuroViz_AI/
├── README.md
├── run_linux.sh
├── run_windows.bat
├── backend/
│   ├── requirements.txt
│   └── app/
│       ├── main.py
│       ├── routes/
│       │   ├── ann.py
│       │   └── cnn.py
│       └── services/
│           ├── ann_engine.py
│           └── cnn_engine.py
└── frontend/
    ├── index.html
    ├── style.css
    └── app.js
```

## Limitations / future improvements

- Grad-CAM is planned but not implemented in this starter release.
- The CNN architecture display is a major-stage overview, not a full graph of every internal ResNet operation.
- ANN trace and XOR training are separate demonstrations.
- The ANN forward trace uses deterministic randomly initialized weights, not a trained model.
- No user accounts, database, or permanent uploaded-image storage are included.
- Trace tensors are held in process memory and are lost when the server restarts; a trace cleanup/expiry policy is a production improvement.
- This is a teaching tool. Classification outputs may be wrong and should not be used for consequential decisions.

## Troubleshooting

- **CNN says unavailable:** inspect `/api/cnn/status`; torch/torchvision may be missing or incompatible. Install a matching pair from the official PyTorch installer.
- **Model download fails:** check internet connectivity and retry. Pretrained weights download on first use.
- **Port is busy:** run `uvicorn app.main:app --reload --port 8001` and open port 8001.
- **Upload fails:** use PNG or JPEG and keep file size at or below 8 MB.
- **ANN input mismatch:** the number of comma-separated values must equal the first layer size.

## Academic note

Use this project to learn, verify calculations, document implementation choices, and prepare to explain the concepts in your own words. Cite model and framework sources in your university report.


## Interactive MLP/CNN Architecture Views (v1.1)

The ANN forward-trace view now renders an SVG multilayer-perceptron diagram with neuron nodes and weighted connection lines based on the real deterministic trace returned by the backend. Layer stepping, replay, and speed controls highlight the current stage. Large layers are visually sampled to keep the diagram readable; the stage values still remain available in the trace detail.

The CNN inference dashboard displays all captured major ResNet18 stages in a horizontal connected stage map. Select a stage or replay the pipeline to highlight it, then inspect the stage and request activation channels where available.
