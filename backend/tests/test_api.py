"""Smoke tests. They use random weights (no download), so they check shapes, hooks and endpoints, not accuracy.
Run from the backend folder:  pytest -q"""
import io
import os

os.environ["NEUROVIZ_WEIGHTS"] = "random"

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _png(w=300, h=200):
    arr = (np.random.rand(h, w, 3) * 255).astype("uint8")
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def test_model_info_has_13_stages():
    r = client.get("/api/cnn/model-info")
    assert r.status_code == 200 and len(r.json()["layers"]) == 13


def test_rejects_invalid_files():
    assert client.post("/api/cnn/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert client.post("/api/cnn/predict", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400


def test_full_flow():
    r = client.post("/api/cnn/predict", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    shapes = {l["id"]: l["out_shape"] for l in j["layers"]}
    assert shapes["conv1"] == [1, 64, 112, 112] and shapes["maxpool"] == [1, 64, 56, 56]
    assert shapes["layer4"] == [1, 512, 7, 7] and shapes["avgpool"] == [1, 512, 1, 1] and shapes["fc"] == [1, 1000]
    assert len(j["top5"]) == 5 and abs(sum(t["score"] for t in j["top5"])) <= 1.0001
    tid = j["trace_id"]
    d = client.get(f"/api/cnn/trace/{tid}/layer/layer1").json()
    assert d["channels"]["count"] == 64 and len(d["extra"]["blocks"]) == 2
    assert client.get(f"/api/cnn/trace/{tid}/layer/relu").json()["extra"]["zero_fraction_out"] > 0
    f = client.get(f"/api/cnn/trace/{tid}/layer/conv1/feature-map/3?size=64")
    assert f.status_code == 200 and f.headers["content-type"] == "image/png"
    assert client.get(f"/api/cnn/trace/{tid}/layer/fc/feature-map/0").status_code == 400
    g = client.post("/api/cnn/gradcam", json={"trace_id": tid})
    assert g.status_code == 200 and g.json()["heat"].startswith("data:image/png")
    e = client.get(f"/api/cnn/trace/{tid}/layer/fc").json()["extra"]["edges"]
    assert len(e["channels"]) == 8 and len(e["classes"]) == 5 and len(e["weights"][0]) == 5
    assert len(client.get(f"/api/cnn/trace/{tid}/layer/avgpool").json()["extra"]["vector"]) == 512
    f1 = client.get("/api/cnn/conv1-filter/5").json()
    assert f1["shape"] == [3, 7, 7] and f1["image"].startswith("data:image/png")
    assert client.get("/api/cnn/conv1-filter/64").status_code == 400
    assert client.get("/api/cnn/trace/missing/layer/conv1").status_code == 404
