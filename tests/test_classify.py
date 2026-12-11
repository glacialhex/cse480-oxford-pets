import math

import numpy as np
import pytest
import torch

from pets import config as C
from pets.classify import (augment, build_classifier, eval_view, freeze, lr_factor, pick_best, sample_trials,
                           train_mode)


def test_trials_are_reproducible_and_inside_the_space():
    a = sample_trials(C.M2_STAGE2_SPACE, 30, 7)
    assert a == sample_trials(C.M2_STAGE2_SPACE, 30, 7)
    assert a != sample_trials(C.M2_STAGE2_SPACE, 30, 8)
    for p in a:
        for name, (kind, *args) in C.M2_STAGE2_SPACE.items():
            if kind == "log":
                assert args[0] * 0.999 <= p[name] <= args[1] * 1.001
            else:
                assert p[name] in args[0]
    assert len({p["seed"] for p in a}) == 30


def test_stage1_fixed_settings_are_applied():
    for p in sample_trials(C.M2_STAGE1_SPACE, C.M2_STAGE1_TRIALS, C.M2_STAGE1_SEED, C.M2_STAGE1_FIXED):
        assert {k: p[k] for k in C.M2_STAGE1_FIXED} == C.M2_STAGE1_FIXED


def test_augment_shapes_range_and_determinism():
    x = torch.randint(0, 256, (6, 256, 256, 3), dtype=torch.uint8)
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    a = augment(x, 0.35, 0.2, g1)
    assert a.shape == (6, 3, 224, 224) and torch.isfinite(a).all()
    assert torch.equal(a, augment(x, 0.35, 0.2, g2))
    lo = (0 - 0.485) / 0.229 - 1e-4
    hi = (1 - 0.406) / 0.225 + 1e-4
    assert a.min() >= lo and a.max() <= hi


def test_full_crop_without_jitter_matches_the_evaluation_view_or_its_mirror():
    # with min_area 1 the crop is the whole image, maybe flipped, except that the random aspect (3/4 to 4/3)
    # can shrink one side by up to 13%; on smooth ramps that is a small, bounded difference
    ramp = torch.linspace(0, 255, 224)
    img = torch.stack([ramp.view(1, -1).expand(224, 224), ramp.view(-1, 1).expand(224, 224),
                       torch.full((224, 224), 128.0)], dim=-1)
    x = img.round().to(torch.uint8).unsqueeze(0).repeat(8, 1, 1, 1)
    a = augment(x, 1.0, 0.0, torch.Generator().manual_seed(3), size=224)
    e = eval_view(x, size=224)
    flips = 0
    for i in range(8):
        same, mirrored = (a[i] - e[i]).abs().mean().item(), (a[i] - e[i].flip(-1)).abs().mean().item()
        assert min(same, mirrored) < 0.3
        flips += mirrored < same
    assert 0 < flips < 8   # some images flipped, some not


def test_lr_schedule_warms_up_then_decays_to_zero():
    f = [lr_factor(s, 10, 100) for s in range(101)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[9:], f[10:]))
    assert f[100] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("name", C.M2_CLASSIFIERS)
def test_head_has_37_outputs_and_four_stage_groups(name):
    model, groups = build_classifier(name, pretrained=False, dropout=0.3)
    assert len(groups) == 4
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 64, 64)).shape == (2, C.N_CLASSES)
    in_groups = {id(p) for g in groups for p in g.parameters()}
    head = [n for n, p in model.named_parameters() if id(p) not in in_groups]
    assert head and all(any(k in n for k in ("fc", "head", "classifier", "norm")) for n in head)


@pytest.mark.parametrize("name", C.M2_CLASSIFIERS)
def test_frozen_stages_do_not_change_during_a_training_step(name):
    torch.manual_seed(0)
    model, groups = build_classifier(name, pretrained=False)
    frozen = freeze(groups, 2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    train_mode(model, frozen)
    loss = torch.nn.functional.cross_entropy(model(torch.randn(4, 3, 64, 64)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    opt.step()
    after = model.state_dict()
    frozen_keys = {k for k in before if any(k.startswith(prefix) for prefix in _prefixes(model, frozen))}
    assert frozen_keys
    for k in frozen_keys:   # weights and BatchNorm running statistics alike
        assert torch.equal(before[k], after[k]), k
    changed = [k for k in before if k not in frozen_keys and before[k].dtype.is_floating_point
               and not torch.equal(before[k], after[k])]
    assert changed


def _prefixes(model, modules):
    ids = {id(m) for g in modules for m in g.modules()}
    return [n + "." for n, m in model.named_modules() if id(m) in ids and n]


def test_pick_best_ranks_by_accuracy_then_f1_then_trial_and_puts_nan_last():
    r = lambda t, a, f: {"params": {"trial": t}, "val_acc": a, "val_f1": f}
    assert pick_best([r(0, 0.8, 0.7), r(1, 0.9, 0.1), r(2, 0.9, 0.2)])["params"]["trial"] == 2
    assert pick_best([r(3, 0.9, 0.2), r(1, 0.9, 0.2)])["params"]["trial"] == 1
    assert pick_best([r(0, math.nan, math.nan), r(1, 0.1, 0.1)])["params"]["trial"] == 1
