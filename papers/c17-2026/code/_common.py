# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Paths, configuration and safe IO for the c17-2026 pipeline.

One place that answers "where is the CSV, where does a stage write, what does
the config say, how is a file written so that a crash never leaves half of it".

Paths resolve in two modes:

* Local: no environment variables, so DATA_DIR and OUTPUT_DIR fall back to
  `<paper>/data` and `<paper>/outputs`.
* Colab: the generated notebook exports DATA_DIR and OUTPUT_DIR pointing into
  the mounted Drive before any stage starts, so results survive a runtime
  recycle.

Every artifact write goes through `_atomic_write` (temporary sibling plus
`os.replace`): a disconnect mid-write leaves the previous file or nothing,
never a truncated file that the next stage would read as complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml

try:  # stage logs are read on Colab and on Windows, where the default is not UTF-8
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:  # noqa: BLE001 - a non-reconfigurable stream is not an error
    pass

HERE = Path(__file__).resolve().parent
BASE = HERE.parent                                   # papers/c17-2026
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data")).resolve()
OUTPUTS = Path(os.environ.get("OUTPUT_DIR", BASE / "outputs")).resolve()
STEPS = OUTPUTS / "steps"                            # one folder per stage
MODELS = OUTPUTS / "models"                          # model caches shared between stages
RAG = OUTPUTS / "rag"                                # machine-readable synthesis (stage 15)
LOGS = OUTPUTS / "logs"                              # written by _colab_runtime and _stage

CONFIG: dict = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8")) or {}
PIPELINE: dict = yaml.safe_load((HERE / "pipeline.yaml").read_text(encoding="utf-8")) or {}
CSV = DATA_DIR / "raw" / CONFIG["data"]["csv"]

MODE = "smoke" if os.environ.get("EXP_FAST") == "1" else "full"

# src/ holds the validated methodology modules (Spanish identifiers, verbatim).
for _p in (HERE, HERE / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# --- hashing -------------------------------------------------------------------

def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# --- input data ------------------------------------------------------------------

def require_csv(csv: Path | None = None) -> Path:
    """Fail early and clearly, naming the Drive path, if the input CSV is absent or altered."""
    path = Path(csv or CSV)
    if not path.is_file():
        raise SystemExit(
            f"\n[MISSING INPUT] {path}\n"
            f"  On Colab it must be at MyDrive/{CONFIG['drive_folder']}/data/raw/{CONFIG['data']['csv']}\n"
            f"  Locally, drop it at {CSV} (see experiments/README.md).\n")
    expected = CONFIG["data"].get("sha256")
    if expected:
        found = sha256_file(path)
        if found != expected:
            raise SystemExit(
                f"\n[SHA-256 MISMATCH] {path}\n  expected {expected}\n  found    {found}\n"
                "  Update config.yaml data.sha256 only if the upstream file really changed.\n")
    return path


# --- atomic writes ---------------------------------------------------------------

def _atomic_write(path: Path, write_fn: Callable[[Path], Any]) -> Path:
    """Write through a temporary sibling, then `os.replace` onto the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _json_default(obj: Any) -> Any:
    """JSON for numpy scalars, timestamps, paths and sets (everything else: str)."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def to_plain(obj: Any) -> Any:
    """Round-trip through JSON so YAML receives only plain types."""
    return json.loads(json.dumps(obj, default=_json_default, ensure_ascii=False))


def write_text(path: Path, text: str) -> Path:
    return _atomic_write(path, lambda p: p.write_text(text, encoding="utf-8"))


def write_json(obj: Any, path: Path) -> Path:
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default)
    return write_text(path, text + "\n")


def write_yaml(obj: Any, path: Path) -> Path:
    text = yaml.safe_dump(to_plain(obj), sort_keys=False, allow_unicode=True, width=100)
    return write_text(path, text)


def write_table(df, path: Path) -> Path:
    """CSV (`.csv`), deterministic gzip CSV (`.csv.gz`) or Parquet (`.parquet`)."""
    path = Path(path)
    name = path.name
    if name.endswith(".parquet"):
        return _atomic_write(path, lambda p: df.to_parquet(p, index=False))
    if name.endswith(".csv.gz"):
        return _atomic_write(path, lambda p: df.to_csv(p, index=False,
                                                       compression={"method": "gzip", "mtime": 0}))
    if name.endswith(".csv"):
        return _atomic_write(path, lambda p: df.to_csv(p, index=False))
    raise ValueError(f"unsupported table format: {path}")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_yaml(path: Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def stage_dir(stage: str) -> Path:
    return STEPS / stage


def load_timings() -> dict:
    path = HERE / "timings.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
