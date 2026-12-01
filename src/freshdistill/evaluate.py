"""Evaluate a saved checkpoint on a split part of the prepared data, or on every crop listed in a manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

from .data import LABELS
from .dataset import ArrayDataset, kamat_cache
from .metrics import metrics
from .models import build_model
from .train import amp_dtype, predict


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_checkpoint(
    model_name: str,
    checkpoint: str | Path,
    data_root: str | Path,
    split: int | None = 0,
    part: str = "test",
    tta: bool = False,
    batch_size: int = 64,
) -> dict:
    """Metrics of a checkpoint on `part` of split `split` (split=None: every crop in manifest.csv).

    Returns the metrics plus per-crop predictions under 'predictions'.
    """
    data_root = Path(data_root)
    device = default_device()
    frame, images, masks = kamat_cache(data_root)
    if split is None:
        ids = frame.crop_id.tolist()
    else:
        ids = json.loads((data_root / "splits" / f"session_s{split}.json").read_text())[part]
    dataset = ArrayDataset([images[i] for i in ids], frame.loc[ids, "class8"].to_numpy(), ids)
    loader = DataLoader(dataset, batch_size=batch_size)
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    logits, y, crop_ids = predict(model, loader, device, amp_dtype(device), tta=tta)
    result = {k: float(v) for k, v in metrics(logits, y).items()}
    result.update(model=model_name, checkpoint=str(checkpoint), split=split, part=part, tta=tta, crops=len(y))
    result["predictions"] = pd.DataFrame(
        dict(
            crop_id=crop_ids,
            label=[LABELS[i] for i in y],
            predicted=[LABELS[i] for i in logits.argmax(1)],
            confidence=softmax(logits, axis=1).max(1),
        )
    )
    return result
