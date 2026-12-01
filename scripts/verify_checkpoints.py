"""Re-evaluate every released checkpoint on its split's test set and compare with the macro-F1 recorded in training.

python scripts/verify_checkpoints.py --data-root outputs/_scratch/full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from freshdistill.evaluate import evaluate_checkpoint
from freshdistill.utils import file_sha256

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="outputs/_scratch/full", help="prepared data (make data)")
    parser.add_argument("--checkpoints", default=str(REPO / "checkpoints"))
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.015,
        help="allowed |F1 difference|; bf16 (A100) vs fp32 flips 0-3 test crops",
    )
    args = parser.parse_args()
    manifest = pd.read_csv(REPO / "checkpoints" / "manifest.csv")
    rows = []
    for r in manifest.itertuples():
        path = Path(args.checkpoints) / r.file
        if not path.exists():
            rows.append(dict(file=r.file, status="missing"))
            continue
        if file_sha256(path) != r.sha256:
            rows.append(dict(file=r.file, status="sha256 mismatch"))
            continue
        result = evaluate_checkpoint(r.model, path, args.data_root, split=int(r.split))
        diff = result["f1_8"] - r.test_f1
        status = "ok" if abs(diff) <= args.tolerance else "differs"
        rows.append(dict(file=r.file, recorded_f1=r.test_f1, evaluated_f1=result["f1_8"], diff=diff, status=status))
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    if (table.status != "ok").any():
        raise SystemExit("Some checkpoints did not reproduce")


if __name__ == "__main__":
    main()
