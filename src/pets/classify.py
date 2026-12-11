"""Milestone 2 classifiers: ImageNet-pretrained networks fine-tuned on TRAIN, with our own training and
evaluation loops, GPU augmentation and a trial sampler shared by both search stages."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv

from . import config as C
from .metrics import accuracy, macro_f1

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# name -> (constructor, weights); the weights are the torchvision ImageNet-1K checkpoints
ARCHITECTURES = {
    "resnet50": (tv.models.resnet50, tv.models.ResNet50_Weights.IMAGENET1K_V2),
    "swin_t": (tv.models.swin_t, tv.models.Swin_T_Weights.IMAGENET1K_V1),
    "convnext_tiny": (tv.models.convnext_tiny, tv.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}


# ------------------------------------------------------------------ trials
def sample_trials(space: dict, n: int, seed: int, fixed: dict | None = None) -> list[dict]:
    """n settings drawn at random from `space` (log-uniform ranges or a choice list), same list for the same seed."""
    rng = np.random.default_rng(seed)
    trials = []
    for i in range(n):
        p = {"trial": i, "seed": seed * 100 + i}
        for name, (kind, *args) in space.items():
            if kind == "log":
                lo, hi = args
                p[name] = float(f"{math.exp(rng.uniform(math.log(lo), math.log(hi))):.3g}")
            elif kind == "choice":
                choices = args[0]
                p[name] = choices[int(rng.integers(len(choices)))]
            else:
                raise ValueError(kind)
        p.update(fixed or {})
        trials.append(p)
    return trials


# ------------------------------------------------------------------ networks
def build_classifier(name: str, n_classes: int = C.N_CLASSES, dropout: float = 0.0, pretrained: bool = True):
    """The network with a new 37-way head, and its four stage groups (earliest first) for freezing.

    Groups: ResNet-50 = stem + layer1, layer2, layer3, layer4. Swin-T and ConvNeXt-T = patch embedding /
    stem + stage 1, then each later stage with the down-sampling layer in front of it. The head is never frozen.
    """
    ctor, weights = ARCHITECTURES[name]
    model = ctor(weights=weights if pretrained else None)
    head = lambda d_in: torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(d_in, n_classes))
    if name == "resnet50":
        model.fc = head(model.fc.in_features)
        m = model
        groups = [torch.nn.ModuleList([m.conv1, m.bn1, m.layer1]), m.layer2, m.layer3, m.layer4]
    elif name == "swin_t":
        model.head = head(model.head.in_features)
        f = model.features
        groups = [torch.nn.ModuleList([f[0], f[1]]), torch.nn.ModuleList([f[2], f[3]]),
                  torch.nn.ModuleList([f[4], f[5]]), torch.nn.ModuleList([f[6], f[7]])]
    elif name == "convnext_tiny":
        model.classifier[2] = head(model.classifier[2].in_features)
        f = model.features
        groups = [torch.nn.ModuleList([f[0], f[1]]), torch.nn.ModuleList([f[2], f[3]]),
                  torch.nn.ModuleList([f[4], f[5]]), torch.nn.ModuleList([f[6], f[7]])]
    else:
        raise ValueError(name)
    return model, groups


def freeze(groups, k: int) -> list[torch.nn.Module]:
    """Freeze the first k stage groups; returns them so that train_mode can keep them in eval mode."""
    frozen = list(groups[:k])
    for g in frozen:
        for p in g.parameters():
            p.requires_grad_(False)
    return frozen


def train_mode(model: torch.nn.Module, frozen: list[torch.nn.Module]) -> None:
    """model.train(), but frozen groups stay in eval mode: their BatchNorm statistics and stochastic depth
    would otherwise keep changing (or dropping blocks) although their weights are fixed."""
    model.train()
    for g in frozen:
        g.eval()


def n_parameters(model, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ------------------------------------------------------------------ images on the GPU
def normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def eval_view(batch_uint8: torch.Tensor, size: int = C.M2_INPUT_SIZE) -> torch.Tensor:
    """Evaluation input: the whole cached image resized to size x size (no crop), normalised."""
    x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return normalise(x)


def augment(batch_uint8: torch.Tensor, min_area: float, jitter: float, gen: torch.Generator,
            size: int = C.M2_INPUT_SIZE) -> torch.Tensor:
    """Training input, done as one batched operation on the GPU:
    random resized crop (area share in [min_area, 1], aspect 3/4 to 4/3) to size x size, horizontal flip
    with probability 0.5, and brightness, contrast and saturation each scaled by a factor in [1-jitter, 1+jitter]."""
    x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    grid = F.affine_grid(crop_theta(x.shape[0], min_area, gen, x.device), [x.shape[0], 3, size, size],
                         align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return normalise(colour_jitter(x, jitter, gen))


def crop_theta(n: int, min_area: float, gen: torch.Generator, dev) -> torch.Tensor:
    """Affine matrices (n x 2 x 3) for a random resized crop with a random horizontal flip, for F.affine_grid."""
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev, generator=gen)
    area = u(min_area, 1.0)
    ratio = torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w = torch.sqrt(area * ratio).clamp(max=1.0)   # crop width and height as a share of the image side
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx = u(-1.0, 1.0) * (1 - w)                   # crop centre in [-1, 1] coordinates, crop kept inside
    cy = u(-1.0, 1.0) * (1 - h)
    flip = torch.where(torch.rand(n, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2] = w * flip, cx
    theta[:, 1, 1], theta[:, 1, 2] = h, cy
    return theta


def colour_jitter(x: torch.Tensor, jitter: float, gen: torch.Generator) -> torch.Tensor:
    """Brightness, contrast and saturation of each image (floats in [0, 1]) scaled by factors in [1-j, 1+j]."""
    n, dev = x.shape[0], x.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=dev, generator=gen)
    if jitter > 0:
        k = lambda: u(1 - jitter, 1 + jitter).view(n, 1, 1, 1)
        x = x * k()
        grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        mean = grey.mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * k() + mean
        grey = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        x = (x - grey) * k() + grey
        x = x.clamp_(0.0, 1.0)
    return x


# ------------------------------------------------------------------ loops
@torch.no_grad()
def predict(model, X: torch.Tensor, batch: int = 128, amp: bool = False) -> torch.Tensor:
    """Logits (float32, on the GPU) for every image of X (uint8, N x H x W x 3)."""
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        with torch.autocast(X.device.type, dtype=torch.float16, enabled=amp):
            out.append(model(eval_view(X[s : s + batch])).float())
    return torch.cat(out)


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up for `warmup` steps, then cosine decay from 1 to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def train_trial(name: str, p: dict, data: dict, device: torch.device, max_epochs: int = C.M2_MAX_EPOCHS,
                patience: int = C.M2_PATIENCE, ckpt_path=None, pretrained: bool = True, log=print) -> dict:
    """Fine-tune one network with the settings p on TRAIN; early stopping and the best epoch by VAL accuracy.

    data: {"Xtr", "ytr", "Xva", "yva"} with images as uint8 tensors on `device` and labels as int64 tensors.
    Returns the per-epoch curves, the best epoch's VAL scores and predictions, timings and sizes; the best
    epoch's weights go to ckpt_path.
    """
    torch.manual_seed(p["seed"])
    gen = torch.Generator(device=device)
    gen.manual_seed(p["seed"])
    model, groups = build_classifier(name, dropout=p["dropout"], pretrained=pretrained)
    frozen = freeze(groups, p["frozen_stages"])
    model.to(device)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=p["lr"], weight_decay=p["weight_decay"])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    aug = C.M2_AUGMENTATION[p["augmentation"]]
    Xtr, ytr, Xva, yva = data["Xtr"], data["ytr"], data["Xva"], data["yva"]
    n, bs = len(Xtr), p["batch_size"]
    steps_per_epoch = n // bs if n % bs < 2 else n // bs + 1   # never a last batch of 1 (BatchNorm)
    total, warmup = max_epochs * steps_per_epoch, C.M2_WARMUP_EPOCHS * steps_per_epoch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    yva_np = yva.cpu().numpy()
    curves, best, wait, step, t_train = [], None, 0, 0, 0.0
    for epoch in range(1, max_epochs + 1):
        train_mode(model, frozen)
        t0 = time.perf_counter()
        order = torch.randperm(n, device=device, generator=gen)
        loss_sum = correct = seen = 0.0
        for b in range(steps_per_epoch):
            idx = order[b * bs : (b + 1) * bs]
            x = augment(Xtr[idx], aug["min_area"], aug["jitter"], gen)
            y = ytr[idx]
            for g in opt.param_groups:
                g["lr"] = p["lr"] * lr_factor(step, warmup, total)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=p["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_epoch = time.perf_counter() - t0
        t_train += t_epoch
        logits_va = predict(model, Xva, amp=amp)
        val_loss = F.cross_entropy(logits_va, yva).item()
        pred = logits_va.argmax(1).cpu().numpy()
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen, "val_loss": val_loss,
               "val_acc": accuracy(yva_np, pred), "val_f1": macro_f1(yva_np, pred, C.N_CLASSES),
               "epoch_s": t_epoch, "lr_end": opt.param_groups[0]["lr"]}
        curves.append(row)
        log(f"  epoch {epoch:2d}  train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f}  "
            f"VAL loss {val_loss:.3f} acc {row['val_acc']:.4f}  {t_epoch:.1f}s")
        if not math.isfinite(row["train_loss"]):
            log("  training diverged (loss is not finite); stopping this trial")
            break
        if best is None or row["val_acc"] > best["val_acc"]:   # ties keep the earlier epoch
            best = {**row, "val_pred": pred.tolist()}
            wait = 0
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(copy.deepcopy(model.state_dict()), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                break
    return {
        "model": name, "params": p, "epochs_run": len(curves), "best_epoch": best["epoch"] if best else None,
        "val_acc": best["val_acc"] if best else float("nan"), "val_f1": best["val_f1"] if best else float("nan"),
        "val_loss": best["val_loss"] if best else float("nan"), "val_pred": best["val_pred"] if best else [],
        "curves": curves, "train_s": t_train,
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "params_total": n_parameters(model), "params_trainable": n_parameters(model, trainable_only=True),
        "checkpoint_mb": ckpt_path.stat().st_size / 2**20 if ckpt_path is not None and ckpt_path.exists() else None,
    }


def pick_best(results: list[dict]) -> dict:
    """Best trial: highest VAL accuracy, then highest VAL macro-F1, then the lower trial number."""
    score = lambda v: v if math.isfinite(v) else -1.0   # a diverged trial ranks last
    return sorted(results, key=lambda r: (-score(r["val_acc"]), -score(r["val_f1"]), r["params"]["trial"]))[0]
