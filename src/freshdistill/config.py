"""Run context: YAML profile, compute device, output folders and the shared logger."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple GPU: run rare unsupported ops on CPU
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass
class Context:
    """Everything a run needs to know about where it is and what it runs."""

    cfg: dict[str, Any]
    device: torch.device
    experiment: Path  # persistent outputs: runs/, hpo/, campaign/, results/, ledger
    work_root: Path  # fast local copy of the prepared data used for training
    store: Path  # persistent copy of the prepared data (restored on a new session)
    code_sha: str

    @property
    def profile(self) -> str:
        return self.cfg["profile"]

    @property
    def smoke(self) -> bool:
        return self.profile == "smoke"

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(self.cfg["seeds"])

    @property
    def runs_root(self) -> Path:
        return self.experiment / "runs"

    @property
    def hpo_root(self) -> Path:
        return self.experiment / "hpo"

    @property
    def camp_root(self) -> Path:
        return self.experiment / "campaign"

    @property
    def results_root(self) -> Path:
        return self.experiment / "results"


_CTX: Context | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        merged[key] = (
            _deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
        )
    return merged


def load_config(name_or_path: str | Path) -> dict[str, Any]:
    """Load a YAML profile by name (``configs/<name>.yaml``) or path; ``extends:`` merges a base file."""
    path = Path(name_or_path)
    if not path.suffix:
        candidates = [CONFIG_DIR / f"{path}.yaml", Path.cwd() / "configs" / f"{path}.yaml"]
        path = next((c for c in candidates if c.exists()), candidates[0])
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = cfg.pop("extends", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    if cfg.get("profile") not in {"smoke", "full"}:
        raise ValueError("profile must be 'smoke' or 'full'")
    return cfg


def _code_sha() -> str:
    if "FD_CODE_SHA" in os.environ:
        return os.environ["FD_CODE_SHA"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def _pick_device(smoke: bool) -> torch.device:
    if smoke:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        raise RuntimeError("No GPU found. Use a GPU runtime, or run the 'smoke' profile on CPU.")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return device


def setup(
    config: str | Path | None = None, root: str | Path | None = None, max_gpu_hours: float | None = None
) -> Context:
    """Create the global run context and its folders.

    Profile: ``config`` argument, else ``$FD_PROFILE``, else 'full'. Budget: argument, else ``$FD_MAX_GPU_HOURS``,
    else the YAML value. Output root: ``root`` argument, else ``$FD_ROOT``, else Google Drive on Colab,
    else ``./outputs``.
    """
    global _CTX
    cfg = load_config(config or os.environ.get("FD_PROFILE", "full"))
    if max_gpu_hours is None and "FD_MAX_GPU_HOURS" in os.environ:
        max_gpu_hours = float(os.environ["FD_MAX_GPU_HOURS"])
    if max_gpu_hours is not None:
        cfg["max_gpu_hours"] = float(max_gpu_hours)
    root = root or os.environ.get("FD_ROOT")
    if root is None and "google.colab" in sys.modules:
        from google.colab import drive

        drive.mount("/content/drive")
        persistent, scratch = Path("/content/drive/MyDrive/freshdistill_v2"), Path("/content/fd2")
    else:
        persistent = Path(root or "outputs").resolve()
        scratch = persistent / "_scratch"
    experiment = persistent / cfg["profile"]
    ctx = Context(
        cfg=cfg,
        device=_pick_device(cfg["profile"] == "smoke"),
        experiment=experiment,
        work_root=scratch / cfg["profile"],
        store=experiment / "data",
        code_sha=_code_sha(),
    )
    for folder in (ctx.work_root, ctx.store, ctx.runs_root, ctx.hpo_root, ctx.camp_root, ctx.results_root):
        folder.mkdir(parents=True, exist_ok=True)
    _CTX = ctx
    name = torch.cuda.get_device_name() if ctx.device.type == "cuda" else ctx.device.type.upper()
    log("Device:", name, "| profile:", ctx.profile, "| outputs:", experiment)
    return ctx


def get() -> Context:
    """The active context; call :func:`setup` first."""
    if _CTX is None:
        raise RuntimeError("freshdistill.config.setup() has not been called")
    return _CTX


def log(*parts: object) -> None:
    """Print a timestamped line and append it to ``<experiment>/log.txt``."""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, parts))
    print(line, flush=True)
    if _CTX is not None:
        with (_CTX.experiment / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
