"""Step 4: frozen Swin-T features (Method 2), cached once to data/cache/backbone_{split}.npy."""
import numpy as np
import torch

from pets import config as C
from pets.backbone import MODEL_NAME, WEIGHTS, build_model, device, extract, n_parameters
from pets.data import load_images
from pets.utils import rss_mb, save_json, set_seed

if __name__ == "__main__":
    set_seed()
    dev = device()
    model = build_model(dev)
    info = {"model": MODEL_NAME, "weights": str(WEIGHTS), "weights_url": WEIGHTS.url,
            "imagenet_top1": WEIGHTS.meta["_metrics"]["ImageNet-1K"]["acc@1"],
            "params_without_head": n_parameters(model), "device": str(dev), "batch": 64,
            "input": "224x224 RGB, ImageNet mean/std", "output_dim": None, "splits": {}}
    for split in C.SPLITS:
        imgs = load_images(split, C.NETWORK_RESOLUTION)
        feats, t = extract(model, imgs)
        np.save(C.CACHE_DIR / f"backbone_{split}.npy", feats)
        info["splits"][split] = {"n": len(imgs), "time_per_image_s": t}
        info["output_dim"] = feats.shape[1]
        print(split, feats.shape, f"{t * 1000:.2f} ms/img on {dev}")
    if dev.type == "mps":
        info["mps_driver_allocated_mb"] = torch.mps.driver_allocated_memory() / 2**20
    info["peak_rss_mb"] = rss_mb()
    save_json(info, C.LOGS_DIR / "backbone_cost.json")
