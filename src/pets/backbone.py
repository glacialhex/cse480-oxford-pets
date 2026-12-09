"""Method 2: frozen ImageNet-pretrained Swin-Tiny (torchvision) as a feature extractor."""
from __future__ import annotations

import time

import numpy as np
import torch
from torchvision.models import Swin_T_Weights, swin_t

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHTS = Swin_T_Weights.IMAGENET1K_V1
MODEL_NAME = "torchvision.models.swin_t"


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(dev: torch.device | None = None) -> torch.nn.Module:
    """Swin-T with the classification layer replaced by identity.

    Forward path: patch embedding -> 4 Swin stages -> LayerNorm -> global average pool ->
    flatten -> (head removed) => one 768-d vector per image.
    """
    model = swin_t(weights=WEIGHTS)
    model.head = torch.nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(dev or device())


def to_tensor(batch_uint8: np.ndarray) -> torch.Tensor:
    """(n, 224, 224, 3) uint8 RGB -> ImageNet-normalised float tensor (n, 3, 224, 224)."""
    x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def _sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def extract(model: torch.nn.Module, images: np.ndarray, batch: int = 64) -> tuple[np.ndarray, float]:
    """Returns (n, 768) float32 features and the mean wall time per image in seconds."""
    dev = next(model.parameters()).device
    out = []
    # warm-up so one-off kernel compilation is not counted in the timing
    model(to_tensor(images[:2]).to(dev))
    _sync(dev)
    t0 = time.perf_counter()
    for s in range(0, len(images), batch):
        x = to_tensor(images[s : s + batch]).to(dev)
        out.append(model(x).float().cpu().numpy())
    _sync(dev)
    return np.concatenate(out).astype(np.float32), (time.perf_counter() - t0) / len(images)


def n_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
