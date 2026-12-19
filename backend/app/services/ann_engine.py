"""NumPy engine for the ANN Explorer: forward-propagation trace and a small XOR training demo.

Everything here is plain NumPy so each step stays inspectable:

* ``trace_forward``  - builds a seeded MLP and returns every layer's z (weighted sum) and output.
* ``train_demo``     - trains a 2-8-1 network on XOR with hand-written backpropagation.

The browser version of the ANN Explorer (``frontend/assets/ann.js``) runs the same maths client-side;
this module exposes it as a REST API (see ``app/routes/ann.py``) so it can be tested and reused.
"""
import numpy as np

ACTIVATIONS = {"relu", "sigmoid", "tanh", "leaky_relu"}


def activate(x, name):
    """Apply the activation function ``name`` element-wise to ``x``."""
    if name == "relu":
        return np.maximum(0, x)
    if name == "sigmoid":
        # Clip so exp() never overflows for very large |x|.
        return 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    if name == "tanh":
        return np.tanh(x)
    if name == "leaky_relu":
        return np.where(x > 0, x, 0.01 * x)
    raise ValueError("Unsupported activation")


def derivative(z, a, name):
    """Derivative of the activation, given pre-activation ``z`` and output ``a = f(z)``."""
    if name == "relu":
        return (z > 0).astype(float)
    if name == "sigmoid":
        return a * (1 - a)
    if name == "tanh":
        return 1 - a * a
    if name == "leaky_relu":
        return np.where(z > 0, 1, 0.01)


def build_network(sizes, activation="relu", seed=7):
    """Create seeded weights (He-style normal init) and zero biases for layer ``sizes``.

    Raises ``ValueError`` for fewer than two layers, sizes outside 1-128, or an unknown activation.
    """
    if len(sizes) < 2 or any(int(s) < 1 or int(s) > 128 for s in sizes):
        raise ValueError("Layer sizes must be 1–128 and include input/output")
    if activation not in ACTIVATIONS:
        raise ValueError("Unsupported activation")
    rng = np.random.default_rng(seed)
    weights = []
    biases = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        weights.append(rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out)))
        biases.append(np.zeros((1, fan_out)))
    return weights, biases


def trace_forward(x, sizes, activation="relu", seed=7):
    """Run one forward pass and record every stage.

    Returns a dict with ``stages`` (input + one entry per layer with ``z``, ``output``, ``weights``,
    ``biases``), the output ``logits``, softmax ``probabilities`` and the ``predicted_index``.
    The last layer is linear (logits); softmax is applied separately.
    """
    weights, biases = build_network(sizes, activation, seed)
    x = np.asarray(x, dtype=float).reshape(1, -1)
    if x.shape[1] != sizes[0]:
        raise ValueError(f"Expected {sizes[0]} input values")

    stages = [{"name": "Input", "type": "input", "output": x.tolist(), "shape": list(x.shape)}]
    a = x
    last = len(weights) - 1
    for i, (w, b) in enumerate(zip(weights, biases)):
        z = a @ w + b  # weighted sum
        out = z if i == last else activate(z, activation)  # output layer stays linear (logits)
        stages.append(
            {
                "name": f"Layer {i + 1}",
                "type": "output" if i == last else "hidden",
                "z": z.tolist(),
                "output": out.tolist(),
                "shape": list(out.shape),
                "weights": w.tolist(),
                "biases": b.tolist(),
                "activation": "linear" if i == last else activation,
            }
        )
        a = out

    logits = a[0]
    e = np.exp(logits - logits.max())  # subtract max for numerical stability
    probs = e / e.sum()
    return {
        "sizes": sizes,
        "activation": activation,
        "stages": stages,
        "logits": logits.tolist(),
        "probabilities": probs.tolist(),
        "predicted_index": int(probs.argmax()),
    }


def train_demo(epochs=300, lr=0.08, activation="tanh"):
    """Train a 2-8-1 network on the four-point XOR dataset with full-batch gradient descent (MSE loss).

    ``epochs`` is clipped to 1-2000 and ``lr`` to 0.0001-1. Returns predictions and the loss history.
    """
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    Y = np.array([[0], [1], [1], [0]], float)
    sizes = [2, 8, 1]
    rng = np.random.default_rng(7)
    W = [rng.normal(0, 0.8, (2, 8)), rng.normal(0, 0.8, (8, 1))]
    B = [np.zeros((1, 8)), np.zeros((1, 1))]

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -40, 40)))

    losses = []
    epochs = int(np.clip(epochs, 1, 2000))
    lr = float(np.clip(lr, 0.0001, 1))
    for _ in range(epochs):
        # Forward pass
        z1 = X @ W[0] + B[0]
        a1 = activate(z1, activation)
        z2 = a1 @ W[1] + B[1]
        a2 = sigmoid(z2)
        loss = float(np.mean((a2 - Y) ** 2))
        losses.append(loss)
        # Backward pass (chain rule, layer by layer)
        d2 = 2 * (a2 - Y) / len(X) * a2 * (1 - a2)
        dW2 = a1.T @ d2
        dB2 = d2.sum(axis=0, keepdims=True)
        d1 = (d2 @ W[1].T) * derivative(z1, a1, activation)
        dW1 = X.T @ d1
        dB1 = d1.sum(axis=0, keepdims=True)
        # Gradient-descent update
        W[0] -= lr * dW1
        B[0] -= lr * dB1
        W[1] -= lr * dW2
        B[1] -= lr * dB2

    final = sigmoid(activate(X @ W[0] + B[0], activation) @ W[1] + B[1])
    return {
        "dataset": {"X": X.tolist(), "y": Y.tolist()},
        "predictions": final.flatten().tolist(),
        "loss_history": losses,
        "final_loss": losses[-1],
        "epochs": epochs,
        "learning_rate": lr,
        "architecture": sizes,
        "activation": activation,
    }
