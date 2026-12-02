# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jerremi Aron Chancan Labajos
"""Synthetic stand-in for the MININTER records and the INEI denominator.

Used ONLY by the per-paper tests and for a local dry run of the pipeline when
the real files are not available. It reproduces the *shape* of the real data
(header spellings with a BOM and an accented AÑO, Lima split in two units,
accented department names, eight types of which three fade out, district rows,
January peak, a 2026 Jan-Mar tail) so every code path runs. Its numbers mean
nothing and must never be reported.

    python tests/_synthetic.py <data_dir>     # writes <data_dir>/raw/*.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEPTS = ["AMAZONAS", "ÁNCASH", "APURÍMAC", "AREQUIPA", "AYACUCHO", "CAJAMARCA", "CALLAO", "CUSCO",
         "HUANCAVELICA", "HUÁNUCO", "ICA", "JUNÍN", "LA LIBERTAD", "LAMBAYEQUE", "LIMA METROPOLITANA",
         "REGION LIMA", "LORETO", "MADRE DE DIOS", "MOQUEGUA", "PASCO", "PIURA", "PUNO", "SAN MARTÍN",
         "TACNA", "TUMBES", "UCAYALI"]
DEPTS[DEPTS.index("CALLAO")] = "PROV. CONST. DEL CALLAO"
TYPES = {"VIOLENCIA PSICOLOGICA": 18.0, "VIOLENCIA FISICA": 10.0, "VIOLENCIA FISICA Y PSICOLOGICA": 3.0,
         "VIOLENCIA ECONOMICA O PATRIMONIAL": 1.2, "VIOLENCIA SEXUAL": 0.6, "AMENAZA GRAVE": 0.05,
         "MALTRATO SIN LESION": 0.05, "COACCION GRAVE": 0.05}
FADING = {"AMENAZA GRAVE": 2020, "MALTRATO SIN LESION": 2021, "COACCION GRAVE": 2022}
HIGH = {"APURÍMAC", "MOQUEGUA", "MADRE DE DIOS", "AREQUIPA", "TACNA", "CUSCO", "JUNÍN"}


def build(data_dir: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    raw = Path(data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pops = {d: rng.uniform(60_000, 400_000) for d in DEPTS}
    pops["LIMA METROPOLITANA"] = 3_900_000
    pops["REGION LIMA"] = 380_000
    rows = []
    months = [(y, m) for y in range(2018, 2026) for m in range(1, 13)] + [(2026, m) for m in (1, 2, 3)]
    for d in DEPTS:
        n_dist = int(rng.integers(3, 9))
        level = 2.6 if d in HIGH else 1.0
        for t, base in TYPES.items():
            for y, m in months:
                if t in FADING and y > FADING[t]:
                    continue
                season = 1.0 + 0.25 * (m == 1) + 0.1 * np.cos(2 * np.pi * m / 12)
                trend = 1.0 + 0.04 * min(y - 2018, 5) - 0.03 * max(y - 2023, 0)
                lam = base * level * season * trend * pops[d] / 1e5 / 3.0
                for k in range(n_dist):
                    c = rng.poisson(lam / n_dist * rng.uniform(0.5, 1.5))
                    if c > 0:
                        rows.append((t, f"PROV {k % 3}", f"DIST {k}", f"{DEPTS.index(d) + 1:02d}{k:04d}",
                                     y, m, d, int(c)))
    df = pd.DataFrame(rows, columns=["MODALIDAD", "PROV_HECHO", "DIST_HECHO", "UBIGEO_HECHO", "AÑO", "MES",
                                     "DPTO_HECHO", "CANTIDAD"])
    df.to_csv(raw / "Base_datos_DenunciasViolenciaMujer_Marzo2026.csv", index=False, encoding="utf-8-sig")
    merged = {}
    for d, p in pops.items():
        key = "LIMA" if d in ("LIMA METROPOLITANA", "REGION LIMA") else ("CALLAO" if "CALLAO" in d else d)
        merged[key] = merged.get(key, 0) + p * 2.1          # total population (both sexes, all ages)
    pop = pd.DataFrame([(d, y, round(p * (1 + 0.01 * (y - 2018)))) for d, p in merged.items()
                        for y in range(2018, 2027)], columns=["DEPARTMENT", "YEAR", "POPULATION"])
    pop.to_csv(raw / "population_total.csv", index=False)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
