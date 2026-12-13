"""NeuroViz AI - FastAPI entry point. Serves the CNN API and the static frontend."""
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .routes import cnn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="NeuroViz AI", version="1.0")
app.include_router(cnn.router, prefix="/api/cnn", tags=["cnn"])

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")  # must be mounted last
