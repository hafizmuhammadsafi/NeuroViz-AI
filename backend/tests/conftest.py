"""Shared test setup: use random ResNet18 weights so tests never download the 45 MB checkpoint."""
import os

os.environ.setdefault("NEUROVIZ_WEIGHTS", "random")
