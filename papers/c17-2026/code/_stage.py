# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""The stage harness: dependencies, logs, error handling and machine-readable records.

Every `NN_name.py` stage is a short script that declares `RESULTS_VERSION` and
calls `run_stage("NN_name", main, RESULTS_VERSION)`. This module then:

1. **Loads the stage's contract** from pipeline.yaml (title, research
   sub-questions, `depends_on`, `inputs`, `outputs`).
2. **Checks the dependencies before any work**: every stage in `depends_on`
   must have a `summary.json` with `status: ok`, produced in a compatible mode
   (a full run never builds on smoke results), and every declared input file
   must exist. Otherwise the stage stops in seconds with `status: blocked` and
   the exact command that unblocks it.
3. **Logs** to stdout (captured by `_colab_runtime` into
   `outputs/logs/<stage>.log`) with a timestamp, the level and the sub-step,
   and mirrors every record as one JSON line in
   `outputs/logs/<stage>.events.jsonl`, which an AI can read without parsing
   free text.
4. **Handles errors**: an exception is logged with its traceback and the
   sub-step where it happened, recorded in `summary.json` (`status: failed`,
   `error.type`, `error.message`, `error.step`, `error.traceback`) and turned
   into exit code 1, which the runtime appends to `outputs/logs/errors.log`.
   Failed checks (the validated modules' tests, e.g. the anti-leakage test)
   give `status: checks_failed` and exit code 1 as well.
5. **Writes the stage record** `steps/<stage>/summary.json` (+ the same in
   `summary.yaml` and the checks in `tests.csv`): status, timings per
   sub-step, checks, key results with units and source files, and every
   artifact with its description, size, SHA-256, rows and columns. Stage 15
   gathers these records into `outputs/rag/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterator

import _common as C

OK, CHECKS_FAILED, FAILED, BLOCKED = "ok", "checks_failed", "failed", "blocked"
PASS, FAIL, SKIP = "PASA", "FALLA", "OMITIDO"   # the validated modules' vocabulary


class _KeepTests(Exception):
    """Internal: a blocked attempt leaves the previous tests.csv in place."""


class StageError(RuntimeError):
    """An expected, explained failure of a stage."""


class DependencyError(StageError):
    """A dependency did not finish or an input file is missing."""


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# --- the stage contract ----------------------------------------------------------

@dataclass(frozen=True)
class StageSpec:
    id: str
    title: str
    rq: tuple[str, ...]
    gpu: Any
    depends_on: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def load_stage(stage_id: str) -> StageSpec:
    stages = C.PIPELINE.get("stages") or {}
    if stage_id not in stages:
        raise StageError(f"{stage_id} is not declared in pipeline.yaml")
    s = stages[stage_id] or {}
    return StageSpec(id=stage_id, title=s.get("title", stage_id), rq=tuple(s.get("rq") or ()),
                     gpu=s.get("gpu", False), depends_on=tuple(s.get("depends_on") or ()),
                     inputs=tuple(s.get("inputs") or ()), outputs=tuple(s.get("outputs") or ()))


def _smoke_from() -> str | None:
    path = C.HERE / "colab.yaml"
    if not path.is_file():
        return None
    return (C.read_yaml(path) or {}).get("smoke_from")


def _mode_matters(stage_id: str) -> bool:
    """True when the stage's results differ between smoke and full mode."""
    first = _smoke_from()
    return bool(first) and stage_id >= first


def check_dependencies(spec: StageSpec, mode: str) -> list[dict]:
    """Verify every dependency and input before any work; raise DependencyError otherwise."""
    problems, deps = [], []
    for dep in spec.depends_on:
        path = C.STEPS / dep / "summary.json"
        if not path.is_file():
            problems.append(f"{dep} has not run (no {path.relative_to(C.OUTPUTS)})")
            continue
        rec = C.read_json(path)
        deps.append({"stage": dep, "status": rec.get("status"), "mode": rec.get("mode"),
                     "finished": rec.get("finished"), "results_version": rec.get("results_version")})
        if rec.get("status") != OK:
            problems.append(f"{dep} finished with status {rec.get('status')!r}, not 'ok'")
        elif _mode_matters(dep) and rec.get("mode") != mode:
            problems.append(f"{dep} ran in {rec.get('mode')} mode, this stage runs in {mode} mode")
    for rel in spec.inputs:
        if not (C.OUTPUTS / rel).is_file():
            problems.append(f"missing input outputs/{rel}")
    if problems:
        firsts = [d for d in spec.depends_on if any(d in p for p in problems)] or list(spec.depends_on)
        hint = (f"run first: python run_all.py --mode {mode} --to {spec.id}   "
                f"(or, in the notebook, step_range(\"01\", \"{spec.id[:2]}\"))")
        raise DependencyError(f"{spec.id} cannot start:\n  - " + "\n  - ".join(problems)
                              + f"\n  {hint}" + (f"\n  stages involved: {', '.join(firsts)}" if firsts else ""))
    return deps


# --- logging ---------------------------------------------------------------------

class _JsonLines(logging.Handler):
    """One JSON object per log record: machine-readable twin of the stage log."""

    def __init__(self, path: Path, ctx: "StageContext") -> None:
        super().__init__()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("w", encoding="utf-8")
        self.ctx = ctx

    def emit(self, record: logging.LogRecord) -> None:
        try:
            rec = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                   "level": record.levelname, "stage": self.ctx.spec.id, "step": self.ctx.current_step,
                   "message": record.getMessage()}
            if record.exc_info:
                rec["exception"] = "".join(traceback.format_exception(*record.exc_info))
            self.fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self.fh.flush()
        except Exception:  # noqa: BLE001 - logging must never raise
            pass

    def close(self) -> None:
        try:
            self.fh.close()
        finally:
            super().close()


class _StepFilter(logging.Filter):
    def __init__(self, ctx: "StageContext") -> None:
        super().__init__()
        self.ctx = ctx

    def filter(self, record: logging.LogRecord) -> bool:
        record.step = self.ctx.current_step or "-"
        return True


def _setup_logging(ctx: "StageContext") -> logging.Logger:
    log = logging.getLogger(f"c17.{ctx.spec.id}")
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    out = logging.StreamHandler(sys.stdout)
    out.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(step)s | %(message)s", "%H:%M:%S"))
    out.addFilter(_StepFilter(ctx))
    log.addHandler(out)
    log.addHandler(_JsonLines(C.LOGS / f"{ctx.spec.id}.events.jsonl", ctx))
    logging.captureWarnings(True)
    warn_log = logging.getLogger("py.warnings")
    warn_log.handlers = log.handlers
    warn_log.propagate = False
    return log


# --- the context handed to a stage -------------------------------------------------

def _describe_table(df) -> dict:
    return {"rows": int(len(df)), "columns": [str(c) for c in df.columns]}


@dataclass
class StageContext:
    spec: StageSpec
    mode: str
    results_version: int
    out: Path
    log: logging.Logger = None  # type: ignore[assignment]
    current_step: str = ""
    steps: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    key_results: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def smoke(self) -> bool:
        return self.mode == "smoke"

    # sub-steps ------------------------------------------------------------------
    @contextmanager
    def step(self, label: str) -> Iterator[None]:
        """A named sub-step: logged, timed, and named in the error record if it fails."""
        previous, self.current_step = self.current_step, label
        t0 = time.perf_counter()
        self.log.info("start")
        status = "ok"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            dt = time.perf_counter() - t0
            self.steps.append({"step": label, "seconds": round(dt, 3), "status": status})
            self.log.info(f"{status} in {dt:.1f} s")
            if status == "ok":
                self.current_step = previous

    # checks -------------------------------------------------------------------
    def check(self, code: str, name: str, condition: bool, detail: str = "") -> bool:
        state = PASS if condition else FAIL
        self.checks.append({"codigo": code, "test": name, "estado": state, "detalle": detail})
        (self.log.info if condition else self.log.error)(f"[{'OK' if condition else 'FAIL'}] {code} {name}"
                                                          + (f" · {detail}" if detail else ""))
        return bool(condition)

    def skip(self, code: str, name: str, detail: str) -> None:
        self.checks.append({"codigo": code, "test": name, "estado": SKIP, "detalle": detail})
        self.log.warning(f"[SKIP] {code} {name} · {detail}")

    def absorb(self, registry) -> None:
        """Take over the checks recorded by a validated module's RegistroTests."""
        for r in registry.resultados:
            self.checks.append(dict(r))

    @property
    def checks_ok(self) -> bool:
        return all(c["estado"] in (PASS, SKIP) for c in self.checks)

    # results ------------------------------------------------------------------
    def result(self, key: str, value: Any, unit: str = "", description: str = "",
               source: str = "", **extra: Any) -> None:
        """A key number of this stage, with its unit and the file it comes from (for RAG and claims)."""
        self.key_results.append({"key": key, "value": C.to_plain(value), "unit": unit,
                                 "description": description, "source": source, **C.to_plain(extra)})

    def note(self, text: str) -> None:
        self.notes.append(text)
        self.log.info(f"note: {text}")

    # artifacts ------------------------------------------------------------------
    def _register(self, path: Path, description: str, extra: dict | None = None) -> Path:
        path = Path(path)
        rec = {"path": str(path.relative_to(C.OUTPUTS)).replace("\\", "/") if C.OUTPUTS in path.parents
               else str(path), "description": description, "bytes": path.stat().st_size,
               "sha256": C.sha256_file(path), **(extra or {})}
        self.artifacts = [a for a in self.artifacts if a["path"] != rec["path"]] + [rec]
        self.log.info(f"[SAVE] {rec['path']} ({rec['bytes'] / 1024:.1f} KB)")
        return path

    def save_table(self, df, name: str, description: str) -> Path:
        path = C.write_table(df, self.out / name)
        return self._register(path, description, _describe_table(df))

    def save_json(self, obj: Any, name: str, description: str) -> Path:
        return self._register(C.write_json(obj, self.out / name), description)

    def save_yaml(self, obj: Any, name: str, description: str) -> Path:
        return self._register(C.write_yaml(obj, self.out / name), description)

    def register(self, path: Path, description: str) -> Path:
        """Record a file written by a validated module (figures, LaTeX tables)."""
        return self._register(path, description)


# --- environment -------------------------------------------------------------------

def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "cpu_count": os.cpu_count(), "colab": "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch",
                "matplotlib", "pyarrow"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    if "torch" in sys.modules:
        import torch
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return env


# --- the runner -------------------------------------------------------------------

def _estimate(stage_id: str) -> str:
    est = ((C.load_timings().get("stages") or {}).get(stage_id) or {})
    typ = est.get("typical_s")
    if not typ:
        return "no a-priori estimate in timings.yaml"
    return (f"a-priori from timings.yaml: ~{typ / 60:.1f} min (range {est.get('min_s', 0) / 60:.0f}–"
            f"{est.get('max_s', 0) / 60:.0f} min)")


def run_stage(stage_id: str, main: Callable[[StageContext], None], results_version: int,
              argv: list[str] | None = None) -> int:
    """Run one stage under the harness and return its exit code (0 = ok)."""
    ap = argparse.ArgumentParser(description=f"c17-2026 stage {stage_id}")
    ap.add_argument("--mode", choices=("full", "smoke"), default=C.MODE)
    args, _ = ap.parse_known_args(argv)
    if args.mode == "smoke":
        os.environ["EXP_FAST"] = "1"

    spec = load_stage(stage_id)
    out = C.STEPS / stage_id
    out.mkdir(parents=True, exist_ok=True)
    ctx = StageContext(spec=spec, mode=args.mode, results_version=results_version, out=out)
    ctx.log = _setup_logging(ctx)
    started, t0 = _now(), time.perf_counter()
    status, error, deps = OK, None, []

    print("=" * 78, flush=True)
    print(f"c17-2026 · {stage_id} · {spec.title}", flush=True)
    print(f"answers {', '.join(spec.rq) or '—'} · mode {args.mode} · results_version {results_version}", flush=True)
    print(f"{_estimate(stage_id)}", flush=True)
    print("=" * 78, flush=True)
    try:
        ctx.current_step = "dependencies"
        deps = check_dependencies(spec, args.mode)
        ctx.log.info(f"dependencies ok: {', '.join(spec.depends_on) or 'none'}")
        ctx.current_step = ""
        main(ctx)
        if not ctx.checks_ok:
            status = CHECKS_FAILED
            failed = [c for c in ctx.checks if c["estado"] == FAIL]
            ctx.log.error(f"{len(failed)} check(s) failed: " + "; ".join(f"{c['codigo']} {c['test']}" for c in failed))
    except DependencyError as exc:
        status = BLOCKED
        error = {"type": type(exc).__name__, "message": str(exc), "step": "dependencies", "traceback": None}
        ctx.log.error(str(exc))
    except BaseException as exc:  # noqa: BLE001 - every failure must be recorded
        status = FAILED
        tb = traceback.format_exc()
        error = {"type": type(exc).__name__, "message": str(exc), "step": ctx.current_step or "-", "traceback": tb}
        ctx.log.error(f"{type(exc).__name__} in step '{ctx.current_step or '-'}': {exc}", exc_info=True)
        if isinstance(exc, KeyboardInterrupt):
            ctx.log.error("interrupted: completed units are kept; run the stage again to resume")
    finally:
        elapsed = time.perf_counter() - t0
        inputs = []
        for rel in spec.inputs:
            p = C.OUTPUTS / rel
            if p.is_file():
                inputs.append({"path": rel, "bytes": p.stat().st_size, "sha256": C.sha256_file(p)})
        record = {
            "stage": stage_id, "title": spec.title, "rq": list(spec.rq), "status": status,
            "mode": args.mode, "results_version": results_version, "started": started, "finished": _now(),
            "elapsed_s": round(elapsed, 1), "depends_on": deps, "inputs": inputs,
            "declared_outputs": list(spec.outputs), "steps": ctx.steps,
            "checks": {"passed": sum(c["estado"] == PASS for c in ctx.checks),
                       "failed": sum(c["estado"] == FAIL for c in ctx.checks),
                       "skipped": sum(c["estado"] == SKIP for c in ctx.checks), "items": ctx.checks},
            "key_results": ctx.key_results, "notes": ctx.notes, "artifacts": ctx.artifacts,
            "environment": environment(), "error": error,
        }
        missing = [o for o in spec.outputs if not o.endswith("summary.json") and not (C.OUTPUTS / o).is_file()]
        if status == OK and missing:
            record["status"] = status = FAILED
            record["error"] = {"type": "MissingOutputs", "step": "outputs", "traceback": None,
                               "message": "declared outputs not written: " + ", ".join(missing)}
            ctx.log.error(record["error"]["message"])
        try:
            import pandas as pd
            if status == BLOCKED and (out / "summary.json").is_file():
                raise _KeepTests
            C.write_table(pd.DataFrame(ctx.checks, columns=["codigo", "test", "estado", "detalle"]), out / "tests.csv")
        except _KeepTests:
            pass
        except Exception:  # noqa: BLE001 - the summary below is the record of last resort
            ctx.log.exception("could not write tests.csv")
        previous = out / "summary.json"
        keep_previous = (status == BLOCKED and previous.is_file()
                         and (C.read_json(previous) or {}).get("status") == OK)
        if keep_previous:
            # A refused attempt must not erase the record of results that are still on disk and
            # valid for their own mode: write it beside them and leave summary.json alone.
            C.write_json(record, out / "last_blocked_attempt.json")
            ctx.log.error(f"previous results kept; this attempt is recorded in {out.name}/last_blocked_attempt.json")
        else:
            C.write_json(record, out / "summary.json")
            C.write_yaml({k: v for k, v in record.items() if k not in ("environment",)}, out / "summary.yaml")
        ctx.current_step = ""
        print("=" * 78, flush=True)
        print(f"[{stage_id}] status={status} · {elapsed:.1f} s · checks "
              f"{record['checks']['passed']} ok / {record['checks']['failed']} failed / "
              f"{record['checks']['skipped']} skipped · {len(ctx.artifacts)} artifacts", flush=True)
        if error:
            print(f"[{stage_id}] {error['type']}: {error['message']}", flush=True)
        print("=" * 78, flush=True)
        for h in list(ctx.log.handlers):
            h.close()
    return 0 if status == OK else 1
