"""In-memory image caches, augmentation (incl. background swap) and GPU colour jitter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .config import log
from .data import fruit_mask

SIZE, SHORT_SIDE, JITTER = 224, 256, 0.2
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
GRAY = torch.tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
PROBE_COLORS = {
    "white": (245, 245, 245),
    "gray": (128, 128, 128),
    "black": (20, 20, 20),
    "red": (200, 30, 40),
    "orange": (240, 130, 30),
    "yellow": (240, 220, 60),
    "green": (40, 110, 50),
    "blue": (40, 80, 200),
    "purple": (150, 60, 170),
}

_CACHE: dict = {}


def resize_short(image: Image.Image, side: int = SHORT_SIDE) -> Image.Image:
    """Resize so the short side equals `side`."""
    scale = side / min(image.size)
    return image.resize(
        (max(side, round(image.width * scale)), max(side, round(image.height * scale))), Image.Resampling.BICUBIC
    )


def letterbox(image: Image.Image, side: int = SIZE) -> Image.Image:
    """Pad the whole photo to a square with its median border colour, then resize (nothing is cut off)."""
    arr = np.asarray(image)
    rim = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    square = Image.new("RGB", (max(image.size),) * 2, tuple(int(v) for v in np.median(rim, axis=0)))
    square.paste(image, ((square.width - image.width) // 2, (square.height - image.height) // 2))
    return square.resize((side, side), Image.Resampling.BICUBIC)


def kamat_cache(data_root: str | Path) -> tuple[pd.DataFrame, dict, dict]:
    """(manifest indexed by crop_id, crop_id -> uint8 HxWx3 array, crop_id -> foreground mask or None)."""
    key = ("kamat", str(data_root))
    if key not in _CACHE:
        frame = pd.read_csv(Path(data_root) / "manifest.csv")
        images, masks = {}, {}
        for row in frame.itertuples():
            with Image.open(Path(data_root) / row.path) as source:
                arr = np.array(resize_short(source.convert("RGB")))
            images[row.crop_id] = arr
            mask = fruit_mask(arr)
            masks[row.crop_id] = None if mask is None else torch.from_numpy(mask)
        _CACHE[key] = frame.set_index("crop_id", drop=False), images, masks
        log(f"Cached {len(images)} crops; {sum(m is not None for m in masks.values())} with a solid background")
    return _CACHE[key]


def sultana_cache(data_root: str | Path) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Sultana views table and one uint8 array per view (whole photos letterboxed)."""
    key = ("sultana", str(data_root))
    if key not in _CACHE:
        views = pd.read_csv(Path(data_root) / "sultana" / "views.csv")
        arrays = []
        for row in views.itertuples():
            with Image.open(Path(data_root) / row.path) as source:
                image = source.convert("RGB")
            arrays.append(np.array(letterbox(image) if row.view == "whole" else resize_short(image)))
        _CACHE[key] = views, arrays
    return _CACHE[key]


def random_background(h: int, w: int) -> torch.Tensor:
    """Random solid, linear-gradient or smooth-noise background as a uint8 3xHxW tensor."""
    kind = int(torch.randint(3, (1,)))
    if kind == 0:
        return torch.randint(0, 256, (3, 1, 1), dtype=torch.uint8).expand(3, h, w)
    if kind == 1:
        a, b = torch.randint(0, 256, (2, 3, 1, 1)).float()
        t = torch.linspace(0, 1, h if torch.rand(1) < 0.5 else w)
        t = t.view(1, -1, 1) if t.numel() == h else t.view(1, 1, -1)
        return (a * (1 - t) + b * t).expand(3, h, w).round().to(torch.uint8)
    low = torch.rand(1, 3, 4, 4) * 255
    return F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)[0].round().to(torch.uint8)


class ArrayDataset(Dataset):
    """uint8 CHW tensors. Train: random-resized crop + flips (+ optional background swap). Eval: center crop."""

    def __init__(
        self,
        arrays,
        labels,
        ids,
        masks=None,
        train: bool = False,
        smin: float = 0.6,
        bg_prob: float = 0.0,
        bg_color: tuple[int, int, int] | None = None,
    ):
        self.arrays, self.labels, self.ids = arrays, labels, ids
        self.masks = masks or [None] * len(arrays)
        self.train, self.bg_prob, self.bg_color = train, bg_prob, bg_color
        self.tf = (
            v2.Compose(
                [
                    v2.RandomResizedCrop(SIZE, scale=(smin, 1), antialias=True),
                    v2.RandomHorizontalFlip(),
                    v2.RandomVerticalFlip(),
                ]
            )
            if train
            else v2.CenterCrop(SIZE)
        )

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        x = torch.from_numpy(self.arrays[i]).permute(2, 0, 1)
        mask = self.masks[i]
        if mask is not None:
            if self.bg_color is not None:
                x = torch.where(mask, x, torch.tensor(self.bg_color, dtype=torch.uint8).view(3, 1, 1))
            elif self.train and float(torch.rand(1)) < self.bg_prob:
                x = torch.where(mask, x, random_background(*x.shape[1:]))
        return self.tf(x), int(self.labels[i]), int(self.ids[i])


def to_input(x: torch.Tensor, device: torch.device, jitter: float = 0.0) -> torch.Tensor:
    """uint8 batch -> normalised float on `device`, with optional brightness/contrast/saturation jitter.

    No hue jitter: colour carries the ripeness signal.
    """
    x = x.to(device, non_blocking=True).float().div_(255)
    if jitter:
        n = x.shape[0]

        def factor():
            return 1 + (torch.rand(n, 1, 1, 1, device=device) * 2 - 1) * jitter

        x = x * factor()
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * factor() + mean
        gray = (x * GRAY.to(device)).sum(1, keepdim=True)
        x = ((x - gray) * factor() + gray).clamp_(0, 1)
    return (x - MEAN.to(device)) / STD.to(device)
