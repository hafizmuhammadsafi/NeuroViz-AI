"""REST routes for the ANN engine (``/api/ann/*``).

The ANN Explorer page computes everything in the browser, so these endpoints are an optional,
tested reference API over the same logic (forward trace, XOR training, activation catalogue).
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services.ann_engine import trace_forward, train_demo

router = APIRouter()


class TraceRequest(BaseModel):
    inputs: list[float]
    sizes: list[int] = Field(default=[2, 4, 2])
    activation: str = "relu"
    seed: int = 7


class TrainRequest(BaseModel):
    epochs: int = 300
    learning_rate: float = 0.08
    activation: str = "tanh"


@router.post("/trace")
def trace(req: TraceRequest):
    """Forward-propagate ``inputs`` through a seeded MLP and return every stage."""
    try:
        return trace_forward(req.inputs, req.sizes, req.activation, req.seed)
    except Exception as e:  # validation errors from the engine become HTTP 400
        raise HTTPException(400, str(e))


@router.post("/train")
def train(req: TrainRequest):
    """Train the 2-8-1 XOR demo network and return predictions and the loss history."""
    try:
        return train_demo(req.epochs, req.learning_rate, req.activation)
    except Exception as e:
        raise HTTPException(400, str(e))


@router.get("/activation-functions")
def activations():
    """Static catalogue of the activation functions explained in the UI."""
    return {
        "functions": [
            {"name": "Sigmoid", "formula": "1/(1+e^-x)", "range": "(0,1)"},
            {"name": "ReLU", "formula": "max(0,x)", "range": "[0,∞)"},
            {"name": "Tanh", "formula": "tanh(x)", "range": "(-1,1)"},
            {"name": "Leaky ReLU", "formula": "max(0.01x,x)", "range": "(-∞,∞)"},
            {"name": "Softmax", "formula": "exp(zᵢ)/Σexp(zⱼ)", "range": "class scores sum to 1"},
        ]
    }
