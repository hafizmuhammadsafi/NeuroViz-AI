# Project notes

## Educational boundaries

- The ANN Explorer page initialises its weights randomly in the browser each time. The optional REST API
  (`/api/ann/trace`) uses a seeded network, so rerunning with the same seed reproduces the weights.
- The XOR training demo (`/api/ann/train`) is implemented with NumPy gradient calculations and is intended
  as a compact, inspectable example. The ANN Explorer's Training tab trains on a random 120-sample dataset
  generated in the browser.
- ResNet18 feature maps are extracted from actual hooked outputs; the visualization normalizes a selected channel for display.
- Softmax outputs should not be presented as calibrated confidence values.

## Suggested semester presentation sequence

1. Explain the dashboard and goals.
2. Configure a small ANN and trace weighted sum plus activation.
3. Discuss output logits and softmax.
4. Train the network in the Training tab; discuss loss and gradient descent.
5. Compare activation function curves.
6. Upload an image, explain preprocessing, and interpret the top-5.
7. Inspect one feature channel from an intermediate CNN stage.
8. Discuss limitations and future work (training dashboard, expanded residual-block graph).

See also [ARCHITECTURE.md](ARCHITECTURE.md) for the system design.
