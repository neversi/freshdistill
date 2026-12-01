"""Prepare the data once: download, crop, group, split, Sultana views. Later sessions restore the stored copy,
so splits never change between sessions."""

from __future__ import annotations

import json
import shutil
import time

import pandas as pd

from . import config
from .config import log
from .data import (
    image_features,
    infer_groups,
    make_splits,
    mask_sheet,
    prepare_crops,
    synthetic_crops,
    synthetic_sultana,
)
from .dataset import kamat_cache
from .sultana import sultana_views

STORE_FILES = ("manifest.csv", "inventory.csv", "crop_audit.json", "bg_hue_by_class.csv", "split_audit.csv")
STORE_DIRS = ("crops", "splits", "sultana")


def prepare_data() -> pd.DataFrame:
    """Return the crop manifest, building the dataset on first use (real data, or synthetic in the smoke profile)."""
    ctx = config.get()
    work, store = ctx.work_root, ctx.store
    if (store / "READY").exists():
        if not (work / "READY").exists():
            log("Restoring prepared data from", store)
            shutil.copytree(store, work, dirs_exist_ok=True)
        return pd.read_csv(work / "manifest.csv")
    if ctx.smoke:
        frame = synthetic_crops(work)
        sultana = synthetic_sultana(work)
    else:
        from .download import fetch_kamat, fetch_sultana

        frame = prepare_crops(fetch_kamat(work), work)
        frame["session_group"] = infer_groups(frame, image_features(frame, ctx.device, ctx.cfg["pretrained"]))
        sultana = fetch_sultana(work)
    frame.to_csv(work / "manifest.csv", index=False)
    sizes = frame.drop_duplicates("image_id").groupby("session_group").size()
    log(f"Session groups (cosine >= 0.90 within 5 IDs): {len(sizes)} groups, largest {sizes.max()}")
    make_splits(frame, work, ctx.seeds)
    sultana_views(sultana, work, ctx.device, detect=not ctx.smoke)
    for name in STORE_FILES:
        if (work / name).exists():
            shutil.copy2(work / name, store / name)
    for name in STORE_DIRS:
        shutil.copytree(work / name, store / name, dirs_exist_ok=True)
    (store / "READY").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    (work / "READY").write_text("restored")
    return frame


def prepare_and_audit() -> pd.DataFrame:
    """Prepare the data, then save the mask contact sheet and audit files to results/."""
    ctx = config.get()
    frame = prepare_data()
    _, _, masks = kamat_cache(ctx.work_root)
    mask_sheet(frame, ctx.work_root, ctx.results_root / "fig_mask_check.jpg", masks)
    for name in ("crop_audit.json", "bg_hue_by_class.csv"):
        shutil.copy2(ctx.work_root / name, ctx.results_root / name)
    log("Crop audit:", json.dumps(json.loads((ctx.work_root / "crop_audit.json").read_text())))
    return frame
