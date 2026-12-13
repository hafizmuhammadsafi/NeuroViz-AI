"""Pre-download ResNet18 ImageNet weights (~45 MB) so the first request is fast."""
from torchvision import models

models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
print("ResNet18 weights are cached.")
