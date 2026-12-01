"""Maintainer tool: pick the final student checkpoints (split s0) from the campaign archive, verify them against
the run ledger and write release assets plus checkpoints/manifest.csv.

    python scripts/package_checkpoints.py --archive "path/to/stu_ckpt.part_*" --out release/
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd

from freshdistill.utils import file_sha256

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def final_runs() -> list[dict]:
    """The three final arms of every campaign student on split s0: CE base, CE best recipe, KD from the ensemble."""
    decisions = json.loads((RESULTS / "decisions.json").read_text())
    pool = json.loads((RESULTS / "teacher_pool.json").read_text())
    ensemble = "&".join(f"{m}__{pool['recipes'][m]}" for m in pool["pool"])
    runs = []
    for key, value in decisions.items():
        if not key.startswith("student_recipe/"):
            continue
        student, best = key.split("/", 1)[1], value["chosen"]
        arms = {
            "ce-base": f"S_{student}_ce[base]_s0",
            "ce-best": f"S_{student}_ce[{best}]_s0",
            "kd-ens": f"S_{student}_kl[{best}]_from_{ensemble}_s0",
        }
        for tag, run in arms.items():
            if tag == "ce-best" and best == "base":
                continue  # same run as ce-base
            recipe = "base" if tag == "ce-base" else best
            runs.append(dict(file=f"{student}_{tag}_s0.pt", model=student, arm=tag, recipe=recipe, run=run))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="glob of the split tar parts (concatenated in order)")
    parser.add_argument("--out", default="release")
    args = parser.parse_args()
    out = Path(args.out)
    staging = out / "_extract"
    staging.mkdir(parents=True, exist_ok=True)
    runs = final_runs()
    members = [f"campaign/{r['run']}/best.pt" for r in runs]
    parts = sorted(glob.glob(args.archive))
    wanted = set(members)
    with subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as cat:
        with tarfile.open(fileobj=cat.stdout, mode="r|*") as archive:
            for member in archive:
                if member.name in wanted:
                    archive.extract(member, staging, filter="data")
    missing = [m for m in members if not (staging / m).exists()]
    if missing:
        raise FileNotFoundError(f"Not in the archive: {missing}")

    ledger = {}
    for line in (RESULTS / "ledger.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("checkpoint"):
            ledger[entry["config"]["name"]] = entry["checkpoint"]["sha256"]
    campaign = pd.read_csv(RESULTS / "campaign_runs.csv").set_index("run")
    rows = []
    for r, member in zip(runs, members):
        source = staging / member
        sha = file_sha256(source)
        if sha != ledger[r["run"]]:
            raise ValueError(f"{r['run']}: checkpoint hash differs from the ledger")
        shutil.move(source, out / r["file"])
        rows.append(
            dict(
                **r,
                split=0,
                test_f1=campaign.loc[r["run"], "test_f1"],
                test_f1_tta=campaign.loc[r["run"], "test_f1_tta"],
                size_mb=round((out / r["file"]).stat().st_size / 2**20, 1),
                sha256=sha,
            )
        )
    shutil.rmtree(staging)
    manifest = pd.DataFrame(rows)
    (REPO / "checkpoints").mkdir(exist_ok=True)
    manifest.to_csv(REPO / "checkpoints" / "manifest.csv", index=False)
    print(manifest[["file", "test_f1", "size_mb"]].to_string(index=False))
    print(f"{len(rows)} checkpoints, {manifest.size_mb.sum():.0f} MB in {out}")


if __name__ == "__main__":
    main()
