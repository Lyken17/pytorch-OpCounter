import argparse

import torch
from torchvision import models

from thop import profile


def evaluate(name, device):
    model = models.get_model(name, weights=None).to(device)
    size = 299 if name == "inception_v3" else getattr(model, "image_size", 224)
    inputs = torch.randn(1, 3, size, size, device=device)
    return profile(model, (inputs,), verbose=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile TorchVision classification models")
    parser.add_argument("models", nargs="*", help="Model names (default: all classifiers)")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Model | Params(M) | MAC-based ops(G)")
    print("---|---|---")
    for name in args.models or models.list_models(module=models):
        macs, params = evaluate(name, device)
        print(f"{name} | {params / 1e6:.2f} | {macs / 1e9:.2f}")
