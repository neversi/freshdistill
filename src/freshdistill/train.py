"""One training run: config, cross-fitted KD targets, training loop, exports, run ledger and GPU-time budget."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from timm.optim import create_optimizer_v2
from torch.utils.data import DataLoader

from . import config
from .config import log
from .data import N_FOLDS
from .dataset import JITTER, PROBE_COLORS, SIZE, ArrayDataset, kamat_cache, sultana_cache, to_input
from .losses import dkd_loss, mix_batch
from .models import build_model, is_teacher
from .utils import file_sha256, write_json

torch.backends.cudnn.benchmark = True


class BudgetExhausted(RuntimeError):
    pass


class Budget:
    """GPU-hour budget across sessions: wall time of finished runs (from meta.json) plus this session."""

    def __init__(self, hours: float, roots: Iterable[Path], enforce: bool = True):
        self.limit, self.start, self.enforce = hours * 3600, time.monotonic(), enforce
        self.before = sum(
            json.loads(p.read_text()).get("wall_s", 0) for root in roots for p in Path(root).rglob("meta.json")
        )

    def used_hours(self) -> float:
        return (self.before + time.monotonic() - self.start) / 3600

    def check(self) -> None:
        if self.enforce and self.used_hours() * 3600 >= self.limit:
            raise BudgetExhausted(f"Training budget of {self.limit / 3600:.1f} h reached")


_budget: Budget | None = None


def start_budget(roots: Iterable[Path]) -> Budget:
    """Start (or restart) the session budget from the configured ``max_gpu_hours``."""
    global _budget
    ctx = config.get()
    _budget = Budget(ctx.cfg["max_gpu_hours"], roots, enforce=not ctx.smoke)
    return _budget


def split_files(data_root: str | Path, seed: int) -> tuple[bytes, bytes]:
    """Raw bytes of the split and cross-fit fold files of split `seed`."""
    splits = Path(data_root) / "splits"
    return (splits / f"session_s{seed}.json").read_bytes(), (splits / f"crossfit_s{seed}.json").read_bytes()


def part_ids(part: str, split: dict, folds: dict) -> list[int]:
    """Crop ids of a split part ('train', 'val', ...), a fold ('fold1') or a train set minus a fold ('train-fold1')."""
    if part in split:
        return list(split[part])
    if part in folds:
        return list(folds[part])
    match = re.fullmatch(r"train-(fold\d)", part)
    if match:
        held = set(folds[match[1]])
        return [i for i in split["train"] if i not in held]
    raise KeyError(part)


def make_cfg(
    name: str,
    model: str,
    seed: int,
    *,
    role: str,
    hp: dict,
    train_part: str = "train",
    val_part: str = "val",
    export: Sequence[str] = (),
    mode: str = "ce",
    teacher: str | None = None,
    targets: str | None = None,
    temp: float | None = None,
    alpha: float | None = None,
    bg_prob: float = 0.0,
    save: bool = False,
    recipe: dict | None = None,
    teacher_root: str = "runs",
    kd_kind: str = "kl",
    epochs: int | None = None,
    tta: bool = False,
) -> dict[str, Any]:
    """Full, JSON-serialisable run configuration.

    recipe keys: 'ls' label smoothing, 'mix' mixup/CutMix probability, 'ema' weight-EMA decay, 'long' epoch factor.
    teacher: run stem of the teacher; 'a&b' averages the logits of several teachers.
    targets: 'cf' cross-fitted (out-of-fold) teacher logits, or 'insample' (teacher trained on the crop).
    """
    ctx = config.get()
    recipe = dict(ls=0.0, mix=0.0, ema=0.0, long=1.0) | (recipe or {})
    kind = "teacher" if is_teacher(model) else "student"
    return dict(
        name=name,
        role=role,
        model=model,
        seed=int(seed),
        train_part=train_part,
        val_part=val_part,
        export=list(export),
        mode=mode,
        teacher=teacher,
        targets=targets,
        temp=None if temp is None else float(temp),
        alpha=None if alpha is None else float(alpha),
        bg_prob=float(bg_prob),
        lr=float(hp["lr"]),
        wd=float(hp["wd"]),
        smin=float(hp["smin"]),
        layer_decay=float(hp["layer_decay"]),
        epochs=epochs or round(ctx.cfg["epochs"][kind] * recipe["long"]),
        recipe={k: float(v) for k, v in recipe.items()},
        teacher_root=teacher_root,
        kd_kind=kd_kind,
        tta=bool(tta),
        batch_size=ctx.cfg["batch_size"],
        jitter=JITTER,
        size=SIZE,
        pretrained=ctx.cfg["pretrained"],
        # DataLoader workers only with CUDA (Linux fork); macOS spawn cannot pickle the datasets.
        workers=min(6, os.cpu_count() or 2) if ctx.device.type == "cuda" else 0,
        max_batches=ctx.cfg["max_batches"],
        save=bool(save),
    )


def kd_lookup(cfg: dict, n: int) -> np.ndarray:
    """Teacher logits per crop id (NaN where missing).

    'cf': each crop from the fold teacher that never trained on it. 'insample': from the full teacher.
    """
    seed, root = cfg["seed"], config.get().experiment / cfg["teacher_root"]
    key = "fold{k}_tta_logits" if cfg["tta"] else "fold{k}_logits"
    tables = []
    for teacher in cfg["teacher"].split("&"):
        lookup = np.full((n, 8), np.nan, np.float32)
        if cfg["targets"] == "insample":
            with np.load(root / f"T_{teacher}_s{seed}" / "outputs.npz") as saved:
                lookup[saved["train_crop_id"]] = saved["train_logits"]
        else:
            for k in range(N_FOLDS):
                with np.load(root / f"T_{teacher}_s{seed}_f{k}" / "outputs.npz") as saved:
                    name = key.format(k=k) if key.format(k=k) in saved else f"fold{k}_logits"
                    lookup[saved[f"fold{k}_crop_id"]] = saved[name]
        tables.append(lookup)
    return np.mean(tables, axis=0)


@torch.inference_mode()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: torch.dtype, tta: bool = False):
    """(logits, labels, ids). tta averages identity, horizontal, vertical and both flips."""
    model.eval()
    logits, labels, ids = [], [], []
    for x, y, i in loader:
        x = to_input(x, device)
        views = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)] if tta else [x]
        with torch.autocast(device.type, dtype=amp, enabled=device.type == "cuda"):
            logits.append(torch.stack([model(v).float() for v in views]).mean(0).cpu().numpy())
        labels.append(y.numpy())
        ids.append(i.numpy())
    return np.concatenate(logits), np.concatenate(labels), np.concatenate(ids)


def amp_dtype(device: torch.device) -> torch.dtype:
    """bfloat16 on Ampere+ GPUs, else float16 (autocast is only enabled on CUDA)."""
    use_cuda = device.type == "cuda"
    return torch.bfloat16 if use_cuda and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def seed_everything(name: str) -> None:
    """Seed torch, numpy and random from the run name, so every run is reproducible on its own."""
    value = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    torch.manual_seed(value)
    np.random.seed(value % 2**32)
    random.seed(value)


def fit_run(cfg: dict, data_root: str | Path, out_root: str | Path) -> dict:
    """Train one run (or return its saved meta if finished) and export logits for `cfg['export']` parts.

    Writes <out_root>/<name>/{meta.json, outputs.npz, best.pt} and appends a line to ledger.jsonl.
    """
    ctx = config.get()
    device = ctx.device
    data_root = Path(data_root)
    run = Path(out_root) / cfg["name"]
    meta_path, out_path = run / "meta.json", run / "outputs.npz"
    split_bytes, fold_bytes = split_files(data_root, cfg["seed"])
    frame, images, masks = kamat_cache(data_root)
    identity = frame[["crop_id", "image_id", "box_idx", "class8", "session_group"]].to_csv(index=False)
    data_hash = hashlib.sha256(split_bytes + fold_bytes + identity.encode()).hexdigest()
    if meta_path.exists() and (out_path.exists() or not cfg["export"]):
        meta = json.loads(meta_path.read_text())
        if meta["config"] != cfg or meta["data_hash"] != data_hash:
            raise ValueError(f"{run.name}: saved run has another configuration or split; use a new output folder")
        return meta
    if _budget is None:
        raise RuntimeError("Call train.start_budget() before training")
    _budget.check()
    run.mkdir(parents=True, exist_ok=True)
    split, folds = json.loads(split_bytes), json.loads(fold_bytes)
    seed_everything(cfg["name"])
    start = time.monotonic()
    use_cuda = device.type == "cuda"
    amp = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp == torch.float16)

    def kamat_loader(ids, train=False, bg_color=None, bg_prob=0.0):
        dataset = ArrayDataset(
            [images[i] for i in ids],
            frame.loc[ids, "class8"].to_numpy(),
            ids,
            [masks[i] for i in ids],
            train=train,
            smin=cfg["smin"],
            bg_prob=bg_prob,
            bg_color=bg_color,
        )
        return DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=train,
            drop_last=train,
            num_workers=cfg["workers"],
            pin_memory=use_cuda,
            persistent_workers=cfg["workers"] > 0,
        )

    train_ids, val_ids = part_ids(cfg["train_part"], split, folds), part_ids(cfg["val_part"], split, folds)
    train_dl = kamat_loader(train_ids, train=True, bg_prob=cfg["bg_prob"])
    val_dl = kamat_loader(val_ids)
    count = np.maximum(np.bincount(frame.loc[train_ids, "class8"].to_numpy(), minlength=8), 1)
    weight = torch.tensor((1 / count) / (1 / count).mean(), dtype=torch.float32, device=device)
    lookup = None
    if cfg["mode"] == "kd":
        table = kd_lookup(cfg, int(frame.crop_id.max()) + 1)
        if not np.isfinite(table[train_ids]).all():
            raise ValueError(f"{run.name}: missing teacher targets for some training crops")
        lookup = torch.from_numpy(table).to(device)

    model = build_model(cfg["model"], cfg["pretrained"]).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    decay = cfg["layer_decay"] if cfg["layer_decay"] < 1 else None
    optimizer = create_optimizer_v2(model, "adamw", lr=cfg["lr"], weight_decay=cfg["wd"], layer_decay=decay)
    for group in optimizer.param_groups:  # timm stores lr_scale; a plain torch scheduler would ignore it
        group["lr"] = cfg["lr"] * group.get("lr_scale", 1.0)
    steps_per_epoch = min(len(train_dl), cfg["max_batches"] or len(train_dl))
    total = steps_per_epoch * cfg["epochs"]

    def lr_factor(step):  # one warm-up epoch, then cosine decay
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        return 0.5 * (1 + math.cos(math.pi * (step - steps_per_epoch) / max(1, total - steps_per_epoch)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    recipe = cfg["recipe"]
    ema = copy.deepcopy(model).eval() if recipe["ema"] else None
    updates = 0
    scored = ema if ema is not None else model

    best, best_epoch, best_state, history = -1.0, 0, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for step, (x, y, crop_id) in enumerate(train_dl):
            if step >= steps_per_epoch:
                break
            x, y = to_input(x, device, cfg["jitter"]), y.to(device, non_blocking=True)
            soft = None
            if lookup is not None:
                soft = F.softmax(lookup[crop_id.to(device)] / cfg["temp"], dim=1)
            targets = F.one_hot(y, 8).float()
            mixed = recipe["mix"] > 0 and cfg["kd_kind"] != "dkd" and float(torch.rand(1)) < recipe["mix"]
            if mixed:
                x, targets, soft = mix_batch(x, y, targets, soft)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp, enabled=use_cuda):
                logits = model(x)
            logits = logits.float()
            if mixed or recipe["ls"]:
                smooth = targets * (1 - recipe["ls"]) + recipe["ls"] / 8
                loss = -(smooth * F.log_softmax(logits, 1) * weight).sum(1).mean()
            else:
                loss = F.cross_entropy(logits, y, weight=weight)
            if lookup is not None and cfg["kd_kind"] == "dkd":
                kd = dkd_loss(logits, lookup[crop_id.to(device)], y, cfg["temp"], 1.0, 8.0)
                loss = (1 - cfg["alpha"]) * loss + cfg["alpha"] * kd
            elif lookup is not None:
                kl = F.kl_div(F.log_softmax(logits / cfg["temp"], dim=1), soft, reduction="batchmean")
                loss = (1 - cfg["alpha"]) * loss + cfg["alpha"] * cfg["temp"] ** 2 * kl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                updates += 1
                ema_decay = min(recipe["ema"], (1 + updates) / (10 + updates))
                with torch.no_grad():
                    for e, p in zip(ema.parameters(), model.parameters()):
                        e.lerp_(p, 1 - ema_decay)
                    for e, b in zip(ema.buffers(), model.buffers()):
                        e.copy_(b)
        val_logits, val_y, _ = predict(scored, val_dl, device, amp)
        score = float(f1_score(val_y, val_logits.argmax(1), labels=range(8), average="macro", zero_division=0))
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch
            if cfg["export"]:
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in scored.state_dict().items()}

    arrays = {}
    if cfg["export"]:
        model.load_state_dict(best_state)
        if cfg["save"]:
            torch.save(best_state, run / "best.pt")
        for part in cfg["export"]:
            if part == "bgprobe":  # test crops on a solid background, re-painted with each probe colour
                ids = [i for i in split["test"] if masks[i] is not None]
                arrays["bg_crop_id"] = np.array(ids, np.int64)
                if ids:
                    arrays["bg_orig_logits"] = predict(model, kamat_loader(ids), device, amp)[0]
                    for color, rgb in PROBE_COLORS.items():
                        arrays[f"bg_{color}_logits"] = predict(model, kamat_loader(ids, bg_color=rgb), device, amp)[0]
            elif part == "sultana":
                views, sultana_arrays = sultana_cache(data_root)
                dataset = ArrayDataset(sultana_arrays, views.rotten.to_numpy(), np.arange(len(views)))
                loader = DataLoader(
                    dataset, batch_size=cfg["batch_size"], num_workers=cfg["workers"], pin_memory=use_cuda
                )
                arrays["sultana_logits"], _, arrays["sultana_row"] = predict(model, loader, device, amp)
            else:
                loader = kamat_loader(part_ids(part, split, folds))
                logits, y, ids = predict(model, loader, device, amp)
                if cfg["tta"]:
                    arrays[f"{part}_tta_logits"] = predict(model, loader, device, amp, tta=True)[0].astype(np.float32)
                arrays.update(
                    {
                        f"{part}_logits": logits.astype(np.float32),
                        f"{part}_y": y.astype(np.int64),
                        f"{part}_crop_id": ids.astype(np.int64),
                        f"{part}_group": frame.loc[ids, "session_group"].to_numpy(np.int64),
                    }
                )
    ckpt = run / "best.pt"
    meta = dict(
        config=cfg,
        data_hash=data_hash,
        best_epoch=best_epoch,
        best_val_f1=best,
        score=float(np.mean(history[-3:])),
        history=history,
        params_m=params_m,
        wall_s=round(time.monotonic() - start, 3),
        device=str(device),
        code_sha=ctx.code_sha,
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
        env=dict(
            torch=torch.__version__,
            timm=timm.__version__,
            python=sys.version.split()[0],
            gpu=torch.cuda.get_device_name() if use_cuda else device.type,
        ),
        checkpoint=dict(path=str(ckpt.relative_to(ctx.experiment)), sha256=file_sha256(ckpt))
        if ckpt.exists()
        else None,
    )
    if arrays:
        with (run / "outputs.npz.partial").open("wb") as output:
            np.savez_compressed(output, **arrays)
        (run / "outputs.npz.partial").replace(out_path)
    write_json(meta_path, meta)
    with (ctx.experiment / "ledger.jsonl").open("a", encoding="utf-8") as ledger:  # append-only, one line per run
        ledger.write(
            json.dumps(
                dict(
                    run=f"{run.parent.name}/{run.name}",
                    meta_sha=file_sha256(meta_path),
                    outputs_sha=file_sha256(out_path) if out_path.exists() else None,
                    **meta,
                )
            )
            + "\n"
        )
    log(
        f"{run.parent.name}/{run.name}: val F1 best {best:.3f} @ {best_epoch}, last-3 {meta['score']:.3f}, "
        f"{meta['wall_s']:.0f}s, budget used {_budget.used_hours():.2f} h"
    )
    return meta
