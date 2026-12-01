"""Kamat crops (EXIF-corrected), session groups, grouped splits, cross-fit folds, background masks, synthetic data."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from .config import log
from .utils import write_json

LABELS = tuple(
    f"{fruit}/{stage}"
    for fruit in ("strawberry", "avocado")
    for stage in ("unripe", "partially_ripe", "ripe", "rotten")
)
IMAGE_PATTERN = re.compile(r"IMG_(\d+)\.(jpg|jpeg|png)", re.IGNORECASE)
PARTS = ("train", "val", "cal", "test")
N_FOLDS = 3  # cross-fit folds of each training set


def parse_boxes(text: str) -> Iterator[tuple[int, tuple[float, float, float, float]]]:
    """Yield (class, (x, y, w, h)) from YOLO label text; zero-size boxes are skipped, malformed lines raise."""
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, *xywh = line.split()
        cls = int(cls)
        xywh = tuple(map(float, xywh))
        if not 0 <= cls < 8 or len(xywh) != 4 or not np.isfinite(xywh).all():
            raise ValueError(f"Invalid YOLO annotation: {line!r}")
        if xywh[2] <= 0 or xywh[3] <= 0:
            continue
        yield cls, xywh


def box_pixels(xywh: Sequence[float], w: int, h: int) -> tuple[int, int, int, int]:
    """Normalised YOLO box -> pixel box with a 20% margin, clipped to the image."""
    x, y, bw, bh = xywh
    return (
        max(0, min(w, math.floor((x - 0.6 * bw) * w))),
        max(0, min(h, math.floor((y - 0.6 * bh) * h))),
        max(0, min(w, math.ceil((x + 0.6 * bw) * w))),
        max(0, min(h, math.ceil((y + 0.6 * bh) * h))),
    )


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two (x0, y0, x1, y1) boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def border_hue(image: Image.Image) -> str:
    """Dominant hue name of the photo border ('other' when the border is mostly unsaturated)."""
    hsv = np.asarray(image.resize((64, 64)).convert("HSV"))
    rim = np.concatenate(
        (hsv[:3].reshape(-1, 3), hsv[-3:].reshape(-1, 3), hsv[3:-3, :3].reshape(-1, 3), hsv[3:-3, -3:].reshape(-1, 3))
    )
    saturated = rim[rim[:, 1] >= 40, 0].astype(int)
    if len(saturated) < len(rim) / 3:
        return "other"
    centers = np.array([0, 22, 42, 85, 170, 205])
    distance = np.abs(saturated[:, None] - centers)
    counts = np.bincount(np.argmin(np.minimum(distance, 256 - distance), axis=1), minlength=6)
    return ("red", "orange", "yellow", "green", "blue", "purple")[counts.argmax()]


def open_upright(path: str | Path) -> tuple[Image.Image, int]:
    """Open an image with its EXIF orientation applied (YOLO boxes refer to the upright image)."""
    with Image.open(path) as source:
        orientation = source.getexif().get(274, 1)
        return ImageOps.exif_transpose(source).convert("RGB"), orientation


def prepare_crops(raw: str | Path, root: str | Path) -> pd.DataFrame:
    """Cut one crop per YOLO box (20% margin, short side >= 32 px) and write the crop audit files."""
    raw, root = Path(raw), Path(root)
    crops = root / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    labels, images = {}, {}
    for path in raw.rglob("*"):
        if not path.is_file():
            continue
        match = IMAGE_PATTERN.fullmatch(path.name)
        if match:
            key, assets = int(match[1]), images
        else:
            match = re.fullmatch(r"IMG_(\d+)\.txt", path.name)
            if not match:
                continue
            key, assets = int(match[1]), labels
        if key in assets:
            raise ValueError(f"More than one original for {path.name}")
        assets[key] = path
    rows, inventory = [], []
    dropped = 0
    for image_id in sorted(images.keys() & labels.keys()):
        image_path, label_path = images[image_id], labels[image_id]
        image, orientation = open_upright(image_path)
        w, h = image.size
        image_hash = hashlib.sha256(image.tobytes()).hexdigest()
        hue = border_hue(image)
        boxes = list(parse_boxes(label_path.read_text(encoding="utf-8-sig")))
        inventory.append(
            dict(
                image_id=image_id,
                source_path=str(image_path.resolve()),
                image_hash=image_hash,
                exif_orientation=orientation,
                boxes=len(boxes),
                background_hue=hue,
            )
        )
        for box_idx, (cls, xywh) in enumerate(boxes):
            x0, y0, x1, y1 = box_pixels(xywh, w, h)
            if min(x1 - x0, y1 - y0) < 32:
                dropped += 1
                continue
            crop = image.crop((x0, y0, x1, y1))
            crop.thumbnail((320, 320), Image.Resampling.LANCZOS)
            path = crops / f"{image_id}_{box_idx}.jpg"
            crop.save(path, quality=95)
            rows.append(
                dict(
                    crop_id=len(rows),
                    image_id=image_id,
                    box_idx=box_idx,
                    class8=cls,
                    fruit=cls // 4,
                    stage=cls % 4,
                    path=path.relative_to(root).as_posix(),
                    w_px=crop.width,
                    h_px=crop.height,
                    source_path=str(image_path.resolve()),
                    image_hash=image_hash,
                    background_hue=hue,
                    exif_orientation=orientation,
                )
            )
    if not rows:
        raise ValueError("No valid YOLO box crops")
    frame = pd.DataFrame(rows)
    inventory = pd.DataFrame(inventory)
    inventory.to_csv(root / "inventory.csv", index=False)
    pd.crosstab(frame.background_hue, frame.class8).to_csv(root / "bg_hue_by_class.csv")
    rotated = inventory.exif_orientation != 1
    stats = dict(
        images=len(inventory),
        crops=len(frame),
        dropped=dropped,
        exif_rotated_images=int(rotated.sum()),
        crops_from_exif_rotated_images=int(frame.exif_orientation.ne(1).sum()),
        class_counts={LABELS[i]: int((frame.class8 == i).sum()) for i in range(8)},
    )
    write_json(root / "crop_audit.json", stats)
    log("Crop audit:", stats)
    return frame


def image_features(frame: pd.DataFrame, device, pretrained: bool = True) -> np.ndarray:
    """L2-normalised ConvNeXt-T embeddings of each original photo (used to find capture sessions)."""
    import timm
    import torch
    from torchvision import transforms as tv

    originals = frame.drop_duplicates("image_id").sort_values("image_id")
    tf = tv.Compose(
        [tv.Resize(256), tv.CenterCrop(224), tv.ToTensor(), tv.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    )
    model = timm.create_model("convnext_tiny.fb_in1k", pretrained=pretrained, num_classes=0).to(device).eval()
    features = []
    with torch.inference_mode():
        for offset in range(0, len(originals), 16):
            batch = [tf(open_upright(path)[0]) for path in originals.source_path.iloc[offset : offset + 16]]
            features.append(torch.nn.functional.normalize(model(torch.stack(batch).to(device)).float()).cpu())
    return torch.cat(features).numpy()


def infer_groups(frame: pd.DataFrame, features: np.ndarray, threshold: float = 0.90, window: int = 5) -> pd.Series:
    """Session group per crop: union of identical photos and of near-duplicates (cosine >= threshold)
    of the same fruit within `window` consecutive image IDs."""
    originals = frame.drop_duplicates("image_id").sort_values("image_id")
    ids = originals.image_id.to_list()
    fruit_sets = frame.groupby("image_id").fruit.agg(set)
    fingerprints = originals.set_index("image_id").image_hash
    parents = {i: i for i in ids}

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def merge(i, j):
        a, b = find(i), find(j)
        parents[max(a, b)] = min(a, b)

    previous = {}
    for image_id, digest in fingerprints.items():
        merge(image_id, previous.setdefault(digest, image_id))
    for row, i in enumerate(ids):
        for other in range(row + 1, len(ids)):
            j = ids[other]
            if j - i > window:
                break
            if fruit_sets[i] & fruit_sets[j] and float(features[row] @ features[other]) >= threshold:
                merge(i, j)
    return frame.image_id.map({i: find(i) for i in ids}).astype(int)


def make_splits(frame: pd.DataFrame, root: str | Path, seeds: Sequence[int]) -> pd.DataFrame:
    """Session-grouped train/val/cal/test splits (5-fold rotation) and N_FOLDS grouped folds of each train set."""
    root = Path(root)
    y = frame.class8.to_numpy()
    groups = frame.session_group.to_numpy()
    labels = set(range(8))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = [test for _, test in cv.split(frame, y, groups)]
    report = []
    for seed in seeds:
        hold_index = (seed + 1) % 5
        held, test = folds[hold_index], folds[seed]
        train = np.concatenate([fold for i, fold in enumerate(folds) if i not in (seed, hold_index)])
        splitter = GroupShuffleSplit(n_splits=1024, test_size=0.5, random_state=seed)
        for left, right in splitter.split(held, y[held], groups[held]):
            if set(y[held[left]]) == set(y[held[right]]) == labels:
                break
        else:
            raise ValueError(f"s{seed}: cannot populate all 8 classes in both val and cal")
        rows = dict(train=train, val=held[left], cal=held[right], test=test)
        group_sets = [set(groups[index]) for index in rows.values()]
        if len(set.union(*group_sets)) != sum(map(len, group_sets)):
            raise RuntimeError(f"s{seed}: overlapping groups")
        crop_ids = frame.crop_id.to_numpy()
        write_json(root / "splits" / f"session_s{seed}.json", {part: crop_ids[i].tolist() for part, i in rows.items()})
        inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=100 + seed)
        cross = {
            f"fold{k}": crop_ids[train[index]].tolist()
            for k, (_, index) in enumerate(inner.split(train, y[train], groups[train]))
        }
        write_json(root / "splits" / f"crossfit_s{seed}.json", cross)
        for part, index in {**rows, **{k: np.flatnonzero(np.isin(crop_ids, v)) for k, v in cross.items()}}.items():
            report.append(
                dict(
                    seed=seed,
                    part=part,
                    crops=len(index),
                    groups=len(set(groups[index])),
                    **{f"class_{i}": int((y[index] == i).sum()) for i in labels},
                )
            )
    report = pd.DataFrame(report)
    report.to_csv(root / "split_audit.csv", index=False)
    return report


def fruit_mask(arr: np.ndarray, tol: float = 38.0) -> np.ndarray | None:
    """Foreground mask of a crop on a solid background, or None if the border colour is not uniform.

    Background = pixels within `tol` (RGB distance) of the median border colour that touch the border.
    """
    a = arr.astype(np.float32)
    rim = np.concatenate(
        [a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)]
    )
    color = np.median(rim, axis=0)
    if (np.linalg.norm(rim - color, axis=1) < tol).mean() < 0.85:
        return None
    near = np.linalg.norm(a - color, axis=2) < tol
    labelled, _ = ndimage.label(near)
    edge = np.unique(np.concatenate([labelled[0], labelled[-1], labelled[:, 0], labelled[:, -1]]))
    background = np.isin(labelled, edge[edge > 0])
    foreground = ndimage.binary_fill_holes(ndimage.binary_opening(~background, iterations=2))
    return foreground if 0.05 <= foreground.mean() <= 0.9 else None


def mask_sheet(
    frame: pd.DataFrame, root: str | Path, path: str | Path, masks: dict, per_class: int = 4, seed: int = 3
) -> None:
    """Contact sheet (crop | background painted magenta) to check the background masks by eye."""
    board = Image.new("RGB", (per_class * 2 * 110, 8 * 115), "white")
    draw = ImageDraw.Draw(board)
    for cls, block in frame.groupby("class8"):
        block = block[block.crop_id.map(lambda i: masks.get(i) is not None)]
        for col, row in enumerate(block.sample(min(per_class, len(block)), random_state=seed).itertuples()):
            with Image.open(Path(root) / row.path) as source:
                arr = np.asarray(source.convert("RGB").resize(masks[row.crop_id].shape[::-1]))
            painted = np.where(masks[row.crop_id][..., None], arr, np.array([255, 0, 255], np.uint8))
            for k, picture in enumerate((arr, painted)):
                tile = Image.fromarray(picture.astype(np.uint8))
                tile.thumbnail((105, 105))
                board.paste(tile, ((2 * col + k) * 110, int(cls) * 115 + 10))
        draw.text((2, int(cls) * 115), LABELS[int(cls)], fill="black")
    board.save(path)


def synthetic_crops(root: str | Path) -> pd.DataFrame:
    """Synthetic photos with YOLO labels on solid backgrounds; same interfaces as the real data (smoke tests)."""
    root = Path(root)
    raw = root / "synthetic_raw"
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    for group in range(12):
        for cls in range(8):
            image_id = 8 * group + cls
            pixels = np.empty((160, 160, 3), np.uint8)
            pixels[:] = rng.integers(60, 255, 3)
            yy, xx = np.mgrid[:160, :160]
            blob = (yy - 80) ** 2 / 45**2 + (xx - 80) ** 2 / 35**2 < 1
            pixels[blob] = (np.array([200, 40, 40]) * (cls % 4 + 1) / 4 + rng.integers(0, 30, 3)).clip(0, 255)
            pixels[blob, cls // 4 + 1] = 120
            Image.fromarray(pixels).save(raw / f"IMG_{image_id}.jpg")
            (raw / f"IMG_{image_id}.txt").write_text(f"{cls} .5 .5 .6 .6\n", encoding="utf-8")
    frame = prepare_crops(raw, root)
    frame["session_group"] = frame.image_id // 8
    return frame


def synthetic_sultana(root: str | Path) -> pd.DataFrame:
    """16 synthetic 'Sultana' photos (8 fresh, 8 rotten) for smoke tests."""
    root = Path(root)
    out = root / "sultana" / "images"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    rows = []
    for k in range(16):
        pixels = np.full((200, 150, 3), 235, np.uint8)
        rotten = (k // 2) % 2
        pixels[50:150, 40:110] = (90, 50, 40) if rotten else (180, 30, 40)
        pixels = (pixels + rng.integers(0, 10, pixels.shape)).clip(0, 255).astype(np.uint8)
        path = out / f"{k:03d}.jpg"
        Image.fromarray(pixels).save(path)
        rows.append(dict(image_id=k, rotten=rotten, source="synthetic", path=path.relative_to(root).as_posix()))
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "sultana" / "index.csv", index=False)
    return frame
