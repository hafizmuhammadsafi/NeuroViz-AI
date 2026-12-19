"""NeuroViz AI - FastAPI entry point.

Serves the REST APIs (``/api/cnn`` for the ResNet18 explorer, ``/api/ann`` for the NumPy ANN engine)
and the static frontend from ``../frontend``.

Run from the ``backend`` folder:  uvicorn app.main:app --reload
"""
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .routes import ann, cnn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="NeuroViz AI", version="1.2.0")
app.include_router(cnn.router, prefix="/api/cnn", tags=["cnn"])
app.include_router(ann.router, prefix="/api/ann", tags=["ann"])

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")  # must be mounted last
