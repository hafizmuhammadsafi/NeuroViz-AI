"""Tests for the NumPy ANN engine and its REST routes (no PyTorch needed)."""
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes import ann
from app.services import ann_engine as E

# Mount only the ANN router, so these tests run even if PyTorch is not installed.
_app = FastAPI()
_app.include_router(ann.router, prefix="/api/ann")
client = TestClient(_app)


def test_activations_known_values():
    x = np.array([-2.0, 0.0, 3.0])
    assert E.activate(x, "relu").tolist() == [0.0, 0.0, 3.0]
    assert E.activate(x, "leaky_relu").tolist() == pytest.approx([-0.02, 0.0, 3.0])
    assert E.activate(np.array([0.0]), "sigmoid")[0] == pytest.approx(0.5)
    assert E.activate(np.array([0.0]), "tanh")[0] == 0.0
    with pytest.raises(ValueError):
        E.activate(x, "nope")


def test_build_network_validation_and_shapes():
    w, b = E.build_network([3, 4, 2])
    assert [m.shape for m in w] == [(3, 4), (4, 2)] and [m.shape for m in b] == [(1, 4), (1, 2)]
    with pytest.raises(ValueError):
        E.build_network([3])  # needs input and output
    with pytest.raises(ValueError):
        E.build_network([3, 500, 2])  # layer too large
    with pytest.raises(ValueError):
        E.build_network([3, 2], activation="nope")


def test_trace_is_reproducible_and_probabilities_sum_to_one():
    a = E.trace_forward([0.6, 0.3, 0.8], [3, 4, 2], "relu", seed=7)
    b = E.trace_forward([0.6, 0.3, 0.8], [3, 4, 2], "relu", seed=7)
    assert a == b  # same seed, same weights
    assert len(a["stages"]) == 3 and a["stages"][-1]["activation"] == "linear"
    assert sum(a["probabilities"]) == pytest.approx(1.0)
    assert a["predicted_index"] == int(np.argmax(a["probabilities"]))
    assert E.trace_forward([0.6, 0.3, 0.8], [3, 4, 2], "relu", seed=8) != a  # different seed


def test_trace_rejects_wrong_input_length():
    with pytest.raises(ValueError):
        E.trace_forward([1, 2], [3, 4, 2])


def test_xor_training_reduces_loss():
    r = E.train_demo(epochs=600, lr=0.5, activation="tanh")
    assert r["loss_history"][-1] < r["loss_history"][0]
    assert r["epochs"] == 600 and len(r["predictions"]) == 4


def test_train_clips_out_of_range_parameters():
    r = E.train_demo(epochs=10**6, lr=50, activation="relu")
    assert r["epochs"] == 2000 and r["learning_rate"] == 1.0


def test_trace_endpoint():
    r = client.post("/api/ann/trace", json={"inputs": [0.1, 0.9], "sizes": [2, 3, 2], "activation": "tanh"})
    assert r.status_code == 200 and len(r.json()["stages"]) == 3
    bad = client.post("/api/ann/trace", json={"inputs": [1.0], "sizes": [2, 3, 2]})
    assert bad.status_code == 400
    assert client.post("/api/ann/trace", json={"inputs": [1, 2], "activation": "nope"}).status_code == 400


def test_train_and_activation_endpoints():
    r = client.post("/api/ann/train", json={"epochs": 20, "learning_rate": 0.1, "activation": "sigmoid"})
    assert r.status_code == 200 and len(r.json()["loss_history"]) == 20
    assert client.post("/api/ann/train", json={"activation": "nope"}).status_code == 400
    names = [f["name"] for f in client.get("/api/ann/activation-functions").json()["functions"]]
    assert names == ["Sigmoid", "ReLU", "Tanh", "Leaky ReLU", "Softmax"]
