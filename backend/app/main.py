from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.routes import ann, cnn

app = FastAPI(title="NeuroViz AI", version="1.0.0", description="Interactive ANN and CNN learning studio")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(ann.router, prefix="/api/ann", tags=["ANN"])
app.include_router(cnn.router, prefix="/api/cnn", tags=["CNN"])

@app.get("/api/health")
def health():
    return {"status": "ok", "project": "NeuroViz AI", "version": "1.0.0"}

frontend = Path(__file__).resolve().parents[2] / "frontend"
app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
