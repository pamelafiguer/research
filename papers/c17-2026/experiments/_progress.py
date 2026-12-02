# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""`#PROG` progress lines for the Colab notebook (COLAB.md, pipeline contract).

A child process must print `#PROG {json}` on stdout; `scripts/_colab_runtime.py`
draws one text bar per `level` (count, %, rate, elapsed, time left). Throttled
per level, so a tight loop cannot flood the notebook. Stage-level progress is
emitted by the runtime itself; these are the work units inside a stage.
"""

from __future__ import annotations

import json
import time

_last: dict[str, tuple[float, int]] = {}
EVERY_S = 0.5


def prog(level: str, n: int, total: int | None, desc: str = "") -> None:
    """Emit one progress tick. Always prints the last unit so the bar closes."""
    now = time.monotonic()
    prev = _last.get(level)
    if prev and now - prev[0] < EVERY_S and not (total and n >= total):
        return
    _last[level] = (now, n)
    print("#PROG " + json.dumps({"level": level, "n": n, "total": total, "desc": desc}), flush=True)
