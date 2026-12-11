"""Milestone 2 segmentation: DeepLabV3 for the three trimap classes and Mask R-CNN for the pet instance, each
with our own training and evaluation loops. Images and masks are 256 x 256 uint8 tensors kept on the GPU."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from . import config as C
from .classify import colour_jitter, crop_theta, lr_factor, normalise

SEM_WEIGHTS = tv.models.segmentation.DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
INS_WEIGHTS = tv.models.detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1


# ------------------------------------------------------------------ metrics (our own)
def seg_confusion(y: np.ndarray, pred: np.ndarray, n: int = 3) -> np.ndarray:
    """n x n pixel counts, rows = true class, columns = predicted class."""
    return np.bincount(y.astype(np.int64).ravel() * n + pred.astype(np.int64).ravel(), minlength=n * n).reshape(n, n)


def seg_scores(cm: np.ndarray) -> dict:
    """Per-class IoU = TP / (TP + FP + FN), their mean, and pixel accuracy, from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    out = {f"iou_{c}": float(v) for c, v in zip(C.SEG_CLASSES, iou)}
    out.update(miou=float(iou.mean()), pixel_acc=float(tp.sum() / cm.sum()))
    return out


def binary_iou(gt: np.ndarray, pred: np.ndarray) -> tuple[int, int]:
    """Intersection and union pixel counts of two boolean masks."""
    return int(np.logical_and(gt, pred).sum()), int(np.logical_or(gt, pred).sum())


# ------------------------------------------------------------------ semantic segmentation
def build_semantic(pretrained: bool = True) -> torch.nn.Module:
    """DeepLabV3-ResNet50: dilated ResNet-50 encoder + ASPP head; the last 1x1 convolution is replaced by a
    3-class one and the auxiliary head is removed."""
    model = tv.models.segmentation.deeplabv3_resnet50(weights=SEM_WEIGHTS if pretrained else None,
                                                      weights_backbone=None, aux_loss=True)
    model.classifier[4] = torch.nn.Conv2d(256, len(C.SEG_CLASSES), kernel_size=1)
    model.aux_classifier = None
    return model


def seg_augment(x_uint8: torch.Tensor, m_uint8: torch.Tensor, min_area: float, jitter: float, gen):
    """The same random crop and flip for an image and its mask (bilinear / nearest), colour jitter on the image."""
    n, size = x_uint8.shape[0], x_uint8.shape[1]
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    grid = F.affine_grid(crop_theta(n, min_area, gen, x.device), [n, 3, size, size], align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    m = F.grid_sample(m_uint8.unsqueeze(1).float(), grid, mode="nearest", padding_mode="reflection",
                      align_corners=False).squeeze(1).long()
    return normalise(colour_jitter(x, jitter, gen)), m


@torch.no_grad()
def predict_semantic(model, X: torch.Tensor, batch: int = 32, amp: bool = False) -> np.ndarray:
    """Predicted class map (N x H x W, uint8) for uint8 images N x H x W x 3."""
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        x = normalise(X[s : s + batch].permute(0, 3, 1, 2).float().div_(255.0))
        with torch.autocast(X.device.type, dtype=torch.float16, enabled=amp):
            out.append(model(x)["out"].argmax(1).to(torch.uint8).cpu())
    return torch.cat(out).numpy()


def train_semantic(p: dict, data: dict, dev: torch.device, max_epochs: int, patience: int, ckpt_path=None,
                   pretrained: bool = True, log=print) -> dict:
    """data: Xtr, Mtr, Xva, Mva (uint8 on dev). Best epoch by VAL mean IoU (ties keep the earlier epoch)."""
    torch.manual_seed(p["seed"])
    gen = torch.Generator(device=dev).manual_seed(p["seed"])
    model = build_semantic(pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    aug = C.M2_AUGMENTATION[p["augmentation"]]
    n, bs = len(data["Xtr"]), p["batch_size"]
    steps = n // bs if n % bs < 2 else n // bs + 1
    total, warmup = max_epochs * steps, steps
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    Mva = data["Mva"].cpu().numpy()
    curves, best, wait, step, t_train = [], None, 0, 0, 0.0
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = torch.randperm(n, device=dev, generator=gen)
        loss_sum = seen = 0.0
        for b in range(steps):
            idx = order[b * bs : (b + 1) * bs]
            x, y = seg_augment(data["Xtr"][idx], data["Mtr"][idx], aug["min_area"], aug["jitter"], gen)
            for g in opt.param_groups:
                g["lr"] = p["lr"] * lr_factor(step, warmup, total)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x)["out"], y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            loss_sum += loss.item() * len(idx)
            seen += len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_epoch = time.perf_counter() - t0
        t_train += t_epoch
        pred = predict_semantic(model, data["Xva"], amp=amp)
        sc = seg_scores(seg_confusion(Mva, pred))
        row = {"epoch": epoch, "train_loss": loss_sum / seen, **{f"val_{k}": v for k, v in sc.items()}, "epoch_s": t_epoch}
        curves.append(row)
        log(f"  epoch {epoch:2d}  train loss {row['train_loss']:.4f}  VAL mIoU {sc['miou']:.4f} "
            f"pixel acc {sc['pixel_acc']:.4f}  {t_epoch:.1f}s")
        if not math.isfinite(row["train_loss"]):
            break
        if best is None or sc["miou"] > best["val_miou"]:
            best, wait = row, 0
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(copy.deepcopy(model.state_dict()), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                break
    return {"params": p, "epochs_run": len(curves), "best_epoch": best["epoch"] if best else None,
            "best": best, "curves": curves, "train_s": t_train,
            "peak_gpu_mb": torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None,
            "params_total": sum(q.numel() for q in model.parameters())}


# ------------------------------------------------------------------ instance segmentation
def build_instance(pretrained: bool = True, size: int = C.SEG_SIZE) -> torch.nn.Module:
    """Mask R-CNN ResNet-50 FPN with new box and mask predictors for 2 classes (background, pet).

    Built exactly as torchvision builds the pretrained model (frozen BatchNorm with eps 0, stem and layer1
    frozen, layer2-4 trainable) whether or not the COCO weights are loaded, so a saved checkpoint loads into
    a model built with pretrained=False. Its own transform keeps the 256 px input (min_size = max_size = 256)
    and normalises with ImageNet statistics."""
    from torchvision.models.detection._utils import overwrite_eps
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
    from torchvision.ops.misc import FrozenBatchNorm2d

    backbone = _resnet_fpn_extractor(tv.models.resnet50(weights=None, norm_layer=FrozenBatchNorm2d), 3)
    model = tv.models.detection.MaskRCNN(backbone, num_classes=91, min_size=size, max_size=size)
    if pretrained:
        model.load_state_dict(INS_WEIGHTS.get_state_dict(progress=True, check_hash=True))
    overwrite_eps(model, 0.0)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


def instance_target(mask: torch.Tensor) -> dict:
    """One pet instance from a trimap (class indices): mask = pet + border pixels, box = their extent."""
    fg = mask > 0
    ys, xs = torch.where(fg)
    box = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float().view(1, 4)
    return {"boxes": box, "labels": torch.ones(1, dtype=torch.int64, device=mask.device),
            "masks": fg.unsqueeze(0).to(torch.uint8)}


def instance_batch(X: torch.Tensor, M: torch.Tensor, flip: torch.Tensor | None = None, jitter: float = 0.0, gen=None):
    """Images as float tensors in [0, 1] (the model normalises them) and targets; optional flips and jitter."""
    x = X.permute(0, 3, 1, 2).float().div_(255.0)
    m = M
    if flip is not None:
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        m = torch.where(flip.view(-1, 1, 1), M.flip(-1), M)
    if jitter > 0:
        x = colour_jitter(x, jitter, gen)
    return list(x), [instance_target(mi) for mi in m]


@torch.no_grad()
def predict_instance(model, X: torch.Tensor, batch: int = 16) -> list[dict]:
    """Per image: boxes, scores, labels and soft masks (N x 1 x H x W), moved to the CPU."""
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xs = list(X[s : s + batch].permute(0, 3, 1, 2).float().div_(255.0))
        out.extend({k: v.cpu() for k, v in o.items()} for o in model(xs))
    return out


def instance_ap(outputs: list[dict], M: np.ndarray) -> dict:
    """Box and mask AP at IoU 0.5 and averaged over 0.5:0.95 (COCO protocol, torchmetrics + pycocotools)."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(iou_type=("bbox", "segm"))
    preds, tgts = [], []
    for o, m in zip(outputs, M):
        preds.append({"boxes": o["boxes"], "scores": o["scores"], "labels": o["labels"],
                      "masks": (o["masks"][:, 0] > 0.5)})
        t = instance_target(torch.from_numpy(m))
        tgts.append({"boxes": t["boxes"], "labels": t["labels"], "masks": t["masks"].bool()})
    metric.update(preds, tgts)
    r = metric.compute()
    return {"box_ap": float(r["bbox_map"]), "box_ap50": float(r["bbox_map_50"]),
            "mask_ap": float(r["segm_map"]), "mask_ap50": float(r["segm_map_50"])}


def instance_pet_masks(outputs: list[dict], threshold: float = C.INS_SCORE_THRESHOLD) -> np.ndarray:
    """Binary pet mask per image: the union of the detections scoring at least `threshold` (mask prob > 0.5)."""
    masks = []
    for o in outputs:
        keep = o["scores"] >= threshold
        m = (o["masks"][keep, 0] > 0.5).any(0) if keep.any() else torch.zeros(o["masks"].shape[-2:], dtype=torch.bool)
        masks.append(m.numpy())
    return np.stack(masks)


def train_instance(p: dict, data: dict, dev: torch.device, max_epochs: int, patience: int, ckpt_path=None,
                   pretrained: bool = True, log=print) -> dict:
    """SGD with momentum, linear warm-up then cosine; the built-in multi-task loss (RPN objectness and box,
    classifier, box regression, mask). Best epoch by VAL mask AP (0.5:0.95); ties keep the earlier epoch."""
    torch.manual_seed(p["seed"])
    gen = torch.Generator(device=dev).manual_seed(p["seed"])
    torch.backends.cudnn.benchmark = False   # proposal counts vary per batch; re-tuning every step is very slow
    model = build_instance(pretrained).to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=p["lr"], momentum=p["momentum"], weight_decay=p["weight_decay"])
    n, bs = len(data["Xtr"]), p["batch_size"]
    steps = math.ceil(n / bs)
    total, warmup = max_epochs * steps, steps
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    Mva = data["Mva"].cpu().numpy()
    curves, best, wait, step, t_train = [], None, 0, 0, 0.0
    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = torch.randperm(n, device=dev, generator=gen)
        sums, seen = {}, 0
        for b in range(steps):
            idx = order[b * bs : (b + 1) * bs]
            flip = torch.rand(len(idx), device=dev, generator=gen) < 0.5
            xs, ts = instance_batch(data["Xtr"][idx], data["Mtr"][idx], flip, 0.1, gen)
            for g in opt.param_groups:
                g["lr"] = p["lr"] * lr_factor(step, warmup, total)
            losses = model(xs, ts)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            step += 1
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(idx)
            sums["total"] = sums.get("total", 0.0) + loss.item() * len(idx)
            seen += len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_epoch = time.perf_counter() - t0
        t_train += t_epoch
        ap = instance_ap(predict_instance(model, data["Xva"]), Mva)
        row = {"epoch": epoch, **{f"train_{k}": v / seen for k, v in sums.items()},
               **{f"val_{k}": v for k, v in ap.items()}, "epoch_s": t_epoch}
        curves.append(row)
        log(f"  epoch {epoch:2d}  train loss {row['train_total']:.4f}  VAL box AP {ap['box_ap']:.4f} "
            f"mask AP {ap['mask_ap']:.4f} (AP50 {ap['mask_ap50']:.4f})  {t_epoch:.1f}s")
        if not math.isfinite(row["train_total"]):
            break
        if best is None or ap["mask_ap"] > best["val_mask_ap"]:
            best, wait = row, 0
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(copy.deepcopy(model.state_dict()), ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                break
    return {"params": p, "epochs_run": len(curves), "best_epoch": best["epoch"] if best else None,
            "best": best, "curves": curves, "train_s": t_train,
            "peak_gpu_mb": torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None,
            "params_total": sum(q.numel() for q in model.parameters())}
