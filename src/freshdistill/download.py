"""Automated download of the two public Mendeley Data datasets (Kamat et al. and Sultana et al.)."""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from PIL import Image, ImageOps

from .config import log
from .data import IMAGE_PATTERN
from .utils import write_json

MENDELEY = "https://data.mendeley.com/public-api/datasets"
KAMAT, SULTANA = "zysvgmxcyz", "bdd69gyhv8"


def http_json(url: str, require: str | None = None, **params: Any) -> Any:
    """GET JSON with retries. Mendeley sometimes returns an error object or a record without files: both retry."""
    for attempt in range(8):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                raise ValueError(f"API error: {data['error']}")
            if require and not data.get(require):
                raise ValueError(f"API response without {require!r}")
            return data
        except (requests.RequestException, ValueError):
            if attempt == 7:
                raise
            time.sleep(min(60, 2**attempt))


def mendeley_folder(dataset: str, name: str, version: int = 1) -> list[dict]:
    """File records of a top-level folder ('root' = files at the top) of a public Mendeley dataset."""
    if name == "root":
        return http_json(f"{MENDELEY}/{dataset}/files", folder_id="root", version=version)
    folders = http_json(f"{MENDELEY}/{dataset}/folders/{version}")
    match = [f for f in folders if f["name"] == name and not f.get("parent_id")]
    if len(match) != 1:
        raise ValueError(f"{dataset}: expected one top-level folder named {name!r}, found {len(match)}")
    return http_json(f"{MENDELEY}/{dataset}/files", folder_id=match[0]["id"], version=version)


def download_file(record: dict, target: Path) -> None:
    """Download one Mendeley file record and verify its SHA-256; skip if the target is already valid."""
    info = record["content_details"]
    expected = info["sha256_hash"]
    if target.exists() and hashlib.file_digest(target.open("rb"), "sha256").hexdigest() == expected:
        return
    temp = target.with_suffix(target.suffix + ".partial")
    for attempt in range(6):
        try:
            digest = hashlib.sha256()
            with requests.get(info["download_url"], stream=True, timeout=(15, 80)) as res, temp.open("wb") as out:
                res.raise_for_status()
                for chunk in res.iter_content(2**20):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != expected:  # storage sometimes serves a 'Not Found' JSON body
                raise OSError("SHA-256 mismatch")
            temp.replace(target)
            return
        except (requests.RequestException, OSError) as exc:
            if attempt == 5:
                raise RuntimeError(f"Download failed for {target.name}") from exc
            time.sleep(min(30, 2**attempt) + random.random())


def download_all(tasks: list[tuple[dict, Path]], label: str, workers: int = 4, rounds: int = 4) -> None:
    """Download (record, target) pairs in parallel; failures are retried in later rounds a minute apart."""

    def attempt(pair: tuple[dict, Path]) -> tuple[dict, Path] | None:
        """The pair if its download failed, else None."""
        try:
            download_file(*pair)
            return None
        except RuntimeError:
            return pair

    pending = list(tasks)
    for round_index in range(rounds):
        failed = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n, result in enumerate(pool.map(attempt, pending), 1):
                if result is not None:
                    failed.append(result)
                if n % 200 == 0:
                    log(f"{label}: {n}/{len(pending)} files checked (round {round_index + 1})")
        if not failed:
            return
        log(f"{label}: {len(failed)} downloads failed; retrying in 60 s")
        pending = failed
        time.sleep(60)
    raise RuntimeError(f"{label}: {len(pending)} files still failing, e.g. {pending[0][1].name}")


def fetch_kamat(root: str | Path) -> Path:
    """Download the original photos and YOLO labels of Kamat et al. (Mendeley zysvgmxcyz v1, ~2 GB)."""
    raw = Path(root) / "kamat_raw"
    for folder in ("images", "labels"):
        (raw / folder).mkdir(parents=True, exist_ok=True)
    # Folder listings stop at 1000 entries, so take the full file list from the dataset record.
    catalog = raw / "catalog.json"
    if catalog.exists():
        record, folders = json.loads(catalog.read_text())
    else:
        record = http_json(f"{MENDELEY}/{KAMAT}", require="files")
        folders = http_json(f"{MENDELEY}/{KAMAT}/folders/1")
        write_json(catalog, [record, folders])
    top = {f["name"]: f["id"] for f in folders if not f.get("parent_id") and f["name"] in ("images", "labels")}
    files = record.get("files") or []
    if len(top) != 2 or not files:
        raise ValueError("Unexpected Kamat catalog layout on Mendeley Data")
    images = {
        int(m[1]): f for f in files if f["folder_id"] == top["images"] and (m := IMAGE_PATTERN.fullmatch(f["filename"]))
    }
    labels = {
        int(m[1]): f
        for f in files
        if f["folder_id"] == top["labels"] and (m := re.fullmatch(r"IMG_(\d+)\.txt", f["filename"]))
    }
    paired = sorted(images.keys() & labels.keys())
    log(f"Kamat catalog: {len(images)} images, {len(labels)} labels, {len(paired)} paired")
    if not paired or len(paired) != len(images):
        raise ValueError(f"Only {len(paired)} of {len(images)} Kamat images have a label file")
    tasks = [
        (asset, raw / folder / asset["filename"])
        for key in paired
        for folder, asset in (("images", images[key]), ("labels", labels[key]))
    ]
    download_all(tasks, "Kamat")
    return raw


class RangeReader(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP range requests (reads one folder of a large zip)."""

    def __init__(self, url: str, session: requests.Session):
        self.session, self.origin, self.pos = session, url, 0
        self._resolve()

    def _resolve(self) -> None:
        response = self.session.get(self.origin, headers={"Range": "bytes=0-0"}, timeout=60)
        if response.status_code != 206:
            raise OSError("Server does not support range requests")
        self.url = response.url
        self.size = int(response.headers["Content-Range"].split("/")[-1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size or not len(buffer):
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        for attempt in range(5):
            try:
                response = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                if response.status_code in (400, 403):  # presigned URL expired
                    self._resolve()
                    continue
                response.raise_for_status()
                data = response.content
                buffer[: len(data)] = data
                self.pos += len(data)
                return len(data)
            except requests.RequestException:
                time.sleep(2**attempt)
        raise OSError(f"Range read failed at byte {self.pos}")


def fetch_sultana(root: str | Path, max_side: int = 1024) -> pd.DataFrame:
    """Extract the 400 strawberry originals (200 fresh, 200 rotten) of Sultana et al. (Mendeley bdd69gyhv8 v1)."""
    root = Path(root)
    out = root / "sultana"
    index = out / "index.csv"
    if index.exists():
        return pd.read_csv(index)
    (out / "images").mkdir(parents=True, exist_ok=True)
    record = next(f for f in mendeley_folder(SULTANA, "root") if f["filename"] == "Original Image.zip")
    url = record["content_details"]["download_url"]
    pattern = re.compile(r"/(Fresh|Rotten)Strawberry/[^/]+\.jpe?g$", re.IGNORECASE)
    rows = []
    with requests.Session() as session:
        try:
            archive = zipfile.ZipFile(io.BufferedReader(RangeReader(url, session), buffer_size=1 << 22))
        except OSError:
            log("Range requests unavailable; downloading the whole Sultana archive (2.8 GB)")
            local = out / "original.zip"
            with session.get(url, stream=True, timeout=(15, 300)) as res, local.open("wb") as handle:
                res.raise_for_status()
                for chunk in res.iter_content(2**22):
                    handle.write(chunk)
            archive = zipfile.ZipFile(local)
        members = sorted(n for n in archive.namelist() if pattern.search(n))
        log(f"Sultana: extracting {len(members)} strawberry photos")
        for k, name in enumerate(members):
            with Image.open(io.BytesIO(archive.read(name))) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            path = out / "images" / f"{k:03d}.jpg"
            image.save(path, quality=95)
            rows.append(
                dict(
                    image_id=k,
                    rotten=int("rotten" in name.lower()),
                    source=name,
                    path=path.relative_to(root).as_posix(),
                )
            )
    frame = pd.DataFrame(rows)
    if sorted(frame.rotten.value_counts().to_dict().items()) != [(0, 200), (1, 200)]:
        log("Warning: expected 200 fresh and 200 rotten Sultana photos, got", frame.rotten.value_counts().to_dict())
    frame.to_csv(index, index=False)
    return frame
