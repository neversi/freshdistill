"""Sultana transfer set: zero-shot strawberry detection (OWLv2) and the input views used for evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import log
from .data import box_iou

BOX_COLUMNS = ["image_id", "rank", "score", "x0", "y0", "x1", "y1"]


def owl_boxes(
    sultana: pd.DataFrame, root: str | Path, device, max_boxes: int = 3, min_relative: float = 0.3
) -> pd.DataFrame:
    """Up to `max_boxes` OWLv2 strawberry boxes per photo with score >= `min_relative` x the best score."""
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    name = "google/owlv2-base-patch16-ensemble"
    processor = Owlv2Processor.from_pretrained(name)
    model = Owlv2ForObjectDetection.from_pretrained(name).to(device).eval()
    # Renamed in transformers 5.
    postprocess = (
        getattr(processor, "post_process_object_detection", None) or processor.post_process_grounded_object_detection
    )
    rows = []
    for row in sultana.itertuples():
        with Image.open(Path(root) / row.path) as source:
            image = source.convert("RGB")
        inputs = processor(text=[["a photo of a strawberry"]], images=image, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        side = max(image.size)  # OWLv2 pads to a square at the bottom/right
        found = postprocess(outputs, threshold=0.02, target_sizes=torch.tensor([[side, side]], device=device))[0]
        scores, boxes = found["scores"].float().cpu().numpy(), found["boxes"].float().cpu().numpy()
        order = np.argsort(-scores)
        kept = []
        for i in order:
            if len(kept) == max_boxes or scores[i] < min_relative * scores[order[0]]:
                break
            x0, y0, x1, y1 = boxes[i].clip(0, None)
            x1, y1 = min(x1, image.width), min(y1, image.height)
            if min(x1 - x0, y1 - y0) < 16:
                continue
            if any(box_iou((x0, y0, x1, y1), other) > 0.5 for other in kept):
                continue
            kept.append((x0, y0, x1, y1))
            rows.append(
                dict(
                    image_id=row.image_id,
                    rank=len(kept),
                    score=float(scores[i]),
                    x0=float(x0),
                    y0=float(y0),
                    x1=float(x1),
                    y1=float(y1),
                )
            )
    return pd.DataFrame(rows, columns=BOX_COLUMNS)


def sultana_views(sultana: pd.DataFrame, root: str | Path, device, detect: bool = True) -> pd.DataFrame:
    """One row per (photo, view): whole (letterboxed), center (Kamat eval transform), det1..det3
    (detector boxes cropped with the same 20% margin as the Kamat crops)."""
    root = Path(root)
    out = root / "sultana" / "views.csv"
    if out.exists():
        return pd.read_csv(out)
    rows = [
        dict(image_id=r.image_id, rotten=r.rotten, view=v, path=r.path, score=np.nan)
        for r in sultana.itertuples()
        for v in ("whole", "center")
    ]
    boxes = owl_boxes(sultana, root, device) if detect else pd.DataFrame(columns=BOX_COLUMNS)
    boxes.to_csv(root / "sultana" / "boxes.csv", index=False)
    (root / "sultana" / "det").mkdir(exist_ok=True)
    by_id = sultana.set_index("image_id")
    for box in boxes.itertuples():
        source = by_id.loc[box.image_id]
        with Image.open(root / source.path) as handle:
            image = handle.convert("RGB")
        cx, cy, bw, bh = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2, box.x1 - box.x0, box.y1 - box.y0
        crop = image.crop(
            (
                max(0, cx - 0.6 * bw),
                max(0, cy - 0.6 * bh),
                min(image.width, cx + 0.6 * bw),
                min(image.height, cy + 0.6 * bh),
            )
        )
        crop.thumbnail((320, 320), Image.Resampling.LANCZOS)
        path = root / "sultana" / "det" / f"{box.image_id:03d}_{box.rank}.jpg"
        crop.save(path, quality=95)
        rows.append(
            dict(
                image_id=box.image_id,
                rotten=int(source.rotten),
                view=f"det{box.rank}",
                path=path.relative_to(root).as_posix(),
                score=box.score,
            )
        )
    views = pd.DataFrame(rows)
    views.to_csv(out, index=False)
    found = boxes.groupby("image_id").size()
    mean = found.mean() if len(found) else 0
    log(f"Sultana detector: boxes for {len(found)}/{len(sultana)} photos, mean {mean:.2f} per photo")
    return views
