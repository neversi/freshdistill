"""Download the released checkpoints listed in checkpoints/manifest.csv and verify their SHA-256.

python scripts/download_checkpoints.py [--repo neversi/freshdistill] [--tag v1.0] [--only mnv3_small_kd-ens_s0.pt]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import requests

from freshdistill.utils import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_REPO = os.environ.get("FD_GITHUB_REPO", "neversi/freshdistill")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=GITHUB_REPO, help="GitHub 'owner/name' (or set $FD_GITHUB_REPO)")
    parser.add_argument("--tag", default="v1.0", help="release tag holding the checkpoints")
    parser.add_argument("--out", default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--only", nargs="*", help="download only these files")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(REPO_ROOT / "checkpoints" / "manifest.csv")
    if args.only:
        manifest = manifest[manifest.file.isin(args.only)]
    for row in manifest.itertuples():
        target = out / row.file
        if target.exists() and file_sha256(target) == row.sha256:
            print("ok  ", row.file)
            continue
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{row.file}"
        print("get ", url)
        with requests.get(url, stream=True, timeout=(15, 300)) as response:
            response.raise_for_status()
            partial = target.with_suffix(".partial")
            with partial.open("wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
        if file_sha256(partial) != row.sha256:
            partial.unlink()
            raise SystemExit(f"{row.file}: SHA-256 mismatch")
        partial.replace(target)
    print(f"{len(manifest)} checkpoints in {out}")


if __name__ == "__main__":
    main()
