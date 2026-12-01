"""Distillation loss (DKD) and batch mixing (mixup / CutMix)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def dkd_loss(
    student: torch.Tensor, teacher: torch.Tensor, y: torch.Tensor, temp: float, alpha: float, beta: float
) -> torch.Tensor:
    """Decoupled KD (Zhao et al., 2022): target-class (TCKD) and non-target-class (NCKD) terms weighted separately."""
    onehot = F.one_hot(y, student.shape[1]).bool()
    ps, pt = F.softmax(student / temp, 1), F.softmax(teacher / temp, 1)
    bs = torch.stack([(ps * onehot).sum(1), (ps * ~onehot).sum(1)], 1).clamp_min(1e-8)
    bt = torch.stack([(pt * onehot).sum(1), (pt * ~onehot).sum(1)], 1).clamp_min(1e-8)
    tckd = F.kl_div(bs.log(), bt, reduction="batchmean")
    log_s = F.log_softmax(student / temp - 1000.0 * onehot, 1)
    soft_t = F.softmax(teacher / temp - 1000.0 * onehot, 1)
    nckd = F.kl_div(log_s, soft_t, reduction="batchmean")
    return temp**2 * (alpha * tckd + beta * nckd)


def mix_batch(x: torch.Tensor, y: torch.Tensor, onehot_targets: torch.Tensor, soft: torch.Tensor | None):
    """Mixup (alpha 0.2) or CutMix (alpha 1) with equal probability; returns (inputs, targets, soft targets)."""
    perm = torch.randperm(x.shape[0], device=x.device)
    if float(torch.rand(1)) < 0.5:
        lam = float(np.random.beta(0.2, 0.2))
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = float(np.random.beta(1.0, 1.0))
        h, w = x.shape[2:]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1, x0, x1 = max(cy - ch // 2, 0), min(cy + ch // 2, h), max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    mixed = lam * onehot_targets + (1 - lam) * onehot_targets[perm]
    return x, mixed, None if soft is None else lam * soft + (1 - lam) * soft[perm]
