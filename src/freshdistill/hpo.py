"""Hyperparameter search on grouped inner folds: model settings and KD temperature/alpha."""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.stats import qmc

from . import config
from .config import log
from .data import N_FOLDS
from .models import family, is_teacher
from .train import fit_run, make_cfg
from .utils import write_json


def candidates(model: str, n: int, spaces: dict) -> list[dict]:
    """Trial 0 is the family's anchor recipe; the others are a Latin hypercube (log scale for lr and wd)."""
    space = spaces[family(model)]
    dims = ["lr", "wd", "smin"] + (["layer_decay"] if space["layer_decay"] else [])
    unit = qmc.LatinHypercube(d=len(dims), seed=0).random(n - 1)
    out = [dict(space["anchor"])]
    for u in unit:
        hp = dict(layer_decay=1.0)
        for value, dim in zip(u, dims):
            lo, hi = space[dim]
            if dim in ("lr", "wd"):
                hp[dim] = float(math.exp(math.log(lo) + value * (math.log(hi) - math.log(lo))))
            else:
                hp[dim] = float(lo + value * (hi - lo))
        out.append(hp)
    return out


def tune_model(model: str) -> dict:
    """Grouped 3-fold CV on split s0's training set; returns the best hyperparameters.

    All trials run on fold 0, the better half also on folds 1-2. Winner: best mean last-3-epoch macro-F1.
    """
    ctx = config.get()
    study = ctx.hpo_root / model
    summary = study / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text())["best"]
    n_trials = ctx.cfg["hpo_trials"]["teacher" if is_teacher(model) else "student"]
    trials = candidates(model, n_trials, ctx.cfg["search_spaces"])

    def score(t, k):
        cfg = make_cfg(
            f"t{t:02d}_f{k}", model, 0, role="hpo", hp=trials[t], train_part=f"train-fold{k}", val_part=f"fold{k}"
        )
        return fit_run(cfg, ctx.work_root, study)["score"]

    scores = {t: [score(t, 0)] for t in range(len(trials))}
    keep = sorted(scores, key=lambda t: -scores[t][0])[: max(1, math.ceil(len(trials) / 2))]
    for t in keep:
        scores[t] += [score(t, k) for k in range(1, N_FOLDS)]
    best = max(keep, key=lambda t: np.mean(scores[t]))
    write_json(
        summary,
        dict(
            model=model,
            trials=trials,
            scores={str(t): s for t, s in scores.items()},
            best_trial=best,
            best=trials[best],
            best_cv_f1=float(np.mean(scores[best])),
        ),
    )
    log(f"HPO {model}: trial {best} {trials[best]} CV macro-F1 {np.mean(scores[best]):.3f}")
    return trials[best]


def tune_kd(teacher: str, student_hp: dict, seed: int) -> dict:
    """KD temperature and alpha per teacher and split, with MobileNetV3-Small on that split's inner folds.

    Test and calibration crops of the split never influence the choice.
    """
    ctx = config.get()
    study = ctx.hpo_root / f"kd_{teacher}_s{seed}"
    summary = study / "summary.json"
    if summary.exists():
        return json.loads(summary.read_text())["best"]
    scores = {}
    for temp, alpha in ctx.cfg["kd_grid"]:
        scores[(temp, alpha)] = [
            fit_run(
                make_cfg(
                    f"T{temp:g}_a{alpha:g}_f{k}",
                    "mnv3_small",
                    seed,
                    role="hpo",
                    hp=student_hp,
                    train_part=f"train-fold{k}",
                    val_part=f"fold{k}",
                    mode="kd",
                    teacher=teacher,
                    targets="cf",
                    temp=temp,
                    alpha=alpha,
                ),
                ctx.work_root,
                study,
            )["score"]
            for k in range(N_FOLDS)
        ]
    temp, alpha = max(scores, key=lambda key: np.mean(scores[key]))
    best = dict(temp=temp, alpha=alpha)
    write_json(
        summary,
        dict(
            teacher=teacher,
            scores={f"T{t:g}_a{a:g}": s for (t, a), s in scores.items()},
            best=best,
            best_cv_f1=float(np.mean(scores[(temp, alpha)])),
        ),
    )
    log(f"KD HPO {teacher} s{seed}: T={temp:g} alpha={alpha:g}")
    return best
