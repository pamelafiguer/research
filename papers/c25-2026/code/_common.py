# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Paths, configuration and safe IO for the c25-2026 pipeline.

One place that answers "where are the input files, where does a stage write,
what does the config say, how is a file written so that a crash never leaves
half of it".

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
import unicodedata
from pathlib import Path
from typing import Any, Callable

import yaml

try:  # stage logs are read on Colab and on Windows, where the default is not UTF-8
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:  # noqa: BLE001 - a non-reconfigurable stream is not an error
    pass

HERE = Path(__file__).resolve().parent
BASE = HERE.parent                                   # papers/c25-2026
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data")).resolve()
OUTPUTS = Path(os.environ.get("OUTPUT_DIR", BASE / "outputs")).resolve()
STEPS = OUTPUTS / "steps"                            # one folder per stage
RAG = OUTPUTS / "rag"                                # machine-readable synthesis (stage 17)
LOGS = OUTPUTS / "logs"                              # written by _colab_runtime and _stage

CONFIG: dict = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8")) or {}


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        base[k] = _merge(dict(base.get(k) or {}), v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


# Tests and dry runs on the synthetic fixture point EXP_CONFIG_OVERRIDE at a small YAML
# (e.g. data.sha256: "" and data.expected: null). Never used for a real run.
if os.environ.get("EXP_CONFIG_OVERRIDE"):
    CONFIG = _merge(CONFIG, yaml.safe_load(Path(os.environ["EXP_CONFIG_OVERRIDE"]).read_text(encoding="utf-8")) or {})
PIPELINE: dict = yaml.safe_load((HERE / "pipeline.yaml").read_text(encoding="utf-8")) or {}
# Trajectory-divergence extension (stages 18-23): its own contracts and parameters, kept
# out of pipeline.yaml / config.yaml so that stages 01-17 keep their fingerprints.
_EXT = HERE / "pipeline_divergence.yaml"
PIPELINE_EXTENSION: dict = yaml.safe_load(_EXT.read_text(encoding="utf-8")) or {} if _EXT.is_file() else {}
PIPELINE.setdefault("stages", {}).update(PIPELINE_EXTENSION.get("stages") or {})
_EXT_FS = HERE / "pipeline_forecast_system.yaml"
PIPELINE.setdefault("stages", {}).update(
    ((yaml.safe_load(_EXT_FS.read_text(encoding="utf-8")) or {}) if _EXT_FS.is_file() else {}).get("stages") or {})
_FS = HERE / "forecast_system.yaml"
FSYS: dict = (yaml.safe_load(_FS.read_text(encoding="utf-8")) or {}) if _FS.is_file() else {}
_DIV = HERE / "divergence.yaml"
DIVERGENCE: dict = (yaml.safe_load(_DIV.read_text(encoding="utf-8")) or {}) if _DIV.is_file() else {}
if os.environ.get("EXP_DIVERGENCE_OVERRIDE"):
    DIVERGENCE = _merge(DIVERGENCE, yaml.safe_load(Path(os.environ["EXP_DIVERGENCE_OVERRIDE"]).read_text(encoding="utf-8")) or {})
RAW = DATA_DIR / "raw"
CSV = RAW / CONFIG["data"]["csv"]

MODE = "smoke" if os.environ.get("EXP_FAST") == "1" else "full"
SEED = int(CONFIG.get("seed", 42))

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def budget(value: Any) -> Any:
    """Resolve a `{full: n, smoke: m}` config entry for the current mode."""
    if isinstance(value, dict) and "full" in value:
        return value["smoke"] if MODE == "smoke" else value["full"]
    return value


def fold(text: Any) -> str:
    """Upper-case, strip, remove accents (Ñ -> N): the key used to match names."""
    s = unicodedata.normalize("NFKD", str(text).strip().upper())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.replace("﻿", "").split())


# --- hashing -------------------------------------------------------------------

def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# --- input data ------------------------------------------------------------------

def _missing(path: Path, what: str) -> SystemExit:
    return SystemExit(
        f"\n[MISSING INPUT] {what}: {path}\n"
        f"  On Colab it must be at MyDrive/{CONFIG['drive_folder']}/data/raw/{path.name}\n"
        f"  Locally, drop it at {path} (see experiments/README.md, 'Input files').\n")


def require_csv(csv: Path | None = None) -> Path:
    """Fail early and clearly, naming the Drive path, if the records CSV is absent or altered."""
    path = Path(csv or CSV)
    if not path.is_file():
        raise _missing(path, "MININTER records")
    expected = CONFIG["data"].get("sha256")
    if expected:
        found = sha256_file(path)
        if found != expected:
            raise SystemExit(
                f"\n[SHA-256 MISMATCH] {path}\n  expected {expected}\n  found    {found}\n"
                "  Update config.yaml data.sha256 only if the upstream file really changed.\n")
    return path


def population_files() -> dict:
    """Which denominator files exist (observation 3). Never raises: a missing primary
    file makes the rate analysis INCOMPLETE, which every stage reports."""
    pc = CONFIG["population"]
    files = {k: RAW / v for k, v in pc["files"].items()}
    present = {k: p.is_file() for k, p in files.items()}
    primary = pc["primary"]
    if primary == "female_15plus" and not pc.get("allow_female_15plus"):
        raise SystemExit("population.primary = female_15plus requires allow_female_15plus: true and a justification "
                         "matching the scope of the cases (observation 3)")
    return {"primary": primary, "files": files, "present": present,
            "rates_available": bool(present.get(primary)),
            "missing_message": (None if present.get(primary) else
                                f"RATE ANALYSIS INCOMPLETE: {files[primary]} is missing "
                                f"(columns DEPARTMENT, YEAR, POPULATION; on Colab MyDrive/{CONFIG['drive_folder']}/data/raw/). "
                                "Stages run on counts and say so; no rate is imputed.")}


def input_files() -> list[Path]:
    """Every raw file that determines the results (hashed into data_quality.json)."""
    pf = population_files()
    return [require_csv()] + [p for k, p in pf["files"].items() if pf["present"][k]]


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


def _finite(obj: Any) -> Any:
    """Replace NaN/inf by None so JSON stays standard (readable by any tool)."""
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    return obj


def to_plain(obj: Any) -> Any:
    """Round-trip through JSON so YAML receives only plain types."""
    return _finite(json.loads(json.dumps(obj, default=_json_default, ensure_ascii=False)))


def write_text(path: Path, text: str) -> Path:
    return _atomic_write(path, lambda p: p.write_text(text, encoding="utf-8"))


def write_json(obj: Any, path: Path) -> Path:
    text = json.dumps(to_plain(obj), indent=2, ensure_ascii=False, default=_json_default)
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


def summary(stage: str) -> dict:
    """The summary.json of a finished stage (empty dict if absent)."""
    p = STEPS / stage / "summary.json"
    return read_json(p) if p.is_file() else {}


def key_result(stage: str, key: str, default: Any = None) -> Any:
    """One key result of a finished stage, by key."""
    for r in summary(stage).get("key_results", []):
        if r.get("key") == key:
            return r.get("value")
    return default


def load_timings() -> dict:
    path = HERE / "timings.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.is_file() else {}
