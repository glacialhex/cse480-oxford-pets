import numpy as np
import pytest
import torch

from pets.segment import binary_iou, instance_target, seg_augment, seg_confusion, seg_scores


def test_seg_scores_match_hand_computed_iou():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    cm = seg_confusion(y, p)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    s = seg_scores(cm)
    assert s["iou_background"] == pytest.approx(1 / 3)   # TP 1, FP 1, FN 1
    assert s["iou_pet"] == pytest.approx(2 / 3)          # TP 2, FP 1, FN 0
    assert s["iou_border"] == pytest.approx(1 / 2)       # TP 1, FP 0, FN 1
    assert s["miou"] == pytest.approx((1 / 3 + 2 / 3 + 1 / 2) / 3)
    assert s["pixel_acc"] == pytest.approx(4 / 6)


def test_binary_iou_counts():
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[:2] = True
    b[1:3] = True
    assert binary_iou(a, b) == (4, 12)


def test_instance_target_merges_border_and_boxes_the_mask():
    m = torch.zeros(10, 12, dtype=torch.uint8)
    m[2:6, 3:9] = 1
    m[6, 3:9] = 2   # border row below the pet
    t = instance_target(m)
    assert t["boxes"].tolist() == [[3.0, 2.0, 9.0, 7.0]]
    assert t["labels"].tolist() == [1]
    assert int(t["masks"].sum()) == 5 * 6


def test_seg_augment_moves_image_and_mask_together():
    # an image whose red channel encodes the class: after any crop and flip, the mask must still agree
    m = torch.zeros(4, 64, 64, dtype=torch.uint8)
    m[:, 16:48, 8:40] = 1
    m[:, 16:48, 40:44] = 2
    x = torch.zeros(4, 64, 64, 3, dtype=torch.uint8)
    x[..., 0] = m * 100
    xa, ma = seg_augment(x, m, 0.5, 0.0, torch.Generator().manual_seed(0))
    red = xa[:, 0] * 0.229 + 0.485   # undo the normalisation of the red channel
    cls_from_red = torch.round(red * 255 / 100).long()
    inner = torch.ones_like(ma, dtype=torch.bool)
    inner[:, [0, -1], :] = False
    inner[:, :, [0, -1]] = False
    agree = (cls_from_red == ma)[inner].float().mean().item()
    assert agree > 0.97   # only pixels on class edges can differ (bilinear versus nearest)


def test_checkpoints_reload_into_models_built_without_weights():
    from pets.segment import build_instance, build_semantic

    for build in (build_semantic, build_instance):
        a, b = build(pretrained=False), build(pretrained=False)
        b.load_state_dict(a.state_dict())   # strict: same keys and shapes


def test_instance_model_keeps_torchvision_frozen_layout():
    from pets.segment import build_instance

    body = build_instance(pretrained=False).backbone.body
    assert not any(p.requires_grad for p in body.layer1.parameters())
    assert all(p.requires_grad for p in body.layer2.parameters())
    assert type(body.bn1).__name__ == "FrozenBatchNorm2d"
