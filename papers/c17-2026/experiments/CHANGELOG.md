# CHANGELOG · module variants and differences

The six modules in `src/` are copies of the `%%writefile` bodies extracted to
`legacy/extracted/` (verbatim, hashes verified against the original notebooks by
`legacy/extracted/SOURCES.json`). This file records which variant is canonical, the hash of
every original, and every line that had to change to fit the step layout.

## Canonical variant

| Module (now) | Source file (legacy) | Source notebook | Cell | sha256 (legacy) | sha256 (now) |
|---|---|---|---|---|---|
| `src/c17_integrity.py` | `c17_fase1_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 11 | `d1ca9c437ca49337e0d58d8e930038f137de84b0d98c1cbc3e7b4492cddaafa3` | `f3d43691ec8c313b86d14c9b45578fa6b9a650a8e253137f72ab57b35cc52f3c` |
| `src/c17_boosted_trees.py` | `c17_fase2_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 13 | `9df9f2d0382ddacbbe6161a36873e6b4b63a830e68af468c3f85b04d2220fa32` | `02ad67fe8f2c72ff6f5ad7e92197270c6f3f061f2975336bb07cb67680717448` |
| `src/c17_deep_models.py` | `c17_fase3_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 17 | `a81699e855e0e9658e734abbd27d2d6e7e408c3630fc9be559254582cd0a7deb` | `12e74dcdd160db16f2497383e8b3cb3fa60d4e087baeac10b0fd1edfc84680a7` |
| `src/c17_statistics.py` | `c17_fase4_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 21 | `dd6a0c650f575b23ea709bfd9df0a264c3273784e754bc729c4b1eb24500857f` | `8f2423d09f0fc3df1c8555929c99dae0bb7f66bc82d2077992e3f5375f6b6834` |
| `src/c17_figures.py` | `c17_graficos_v01.py` | `C17_RutaC_Fase3_Colab_v01 (1).ipynb` | 6 | `278b0e2919331b92342488da14330b355a023e3c57a8978f19eeca9ce039d88d` | `e3c0dd8a17d9df0c53d4228a9bc8e6a64179527de650cc34926c85943f05d10a` |
| `src/c17_figures_stats.py` | `c17_graficos_f4_v01.py` | `C17_RutaC_Reproducibility.ipynb` | 19 | `f4f5ed67c6efdb441c6a8aa1b205e8f739b124cd57e47c2345ed9233ee1ea60b` | `5268aa37d54c863a8a9cf8a275822219f79a6ff788b0a4549af9912570cedd0d` |

Why these: the Reproducibility notebook is the last curated copy of the four computational phases
and of the Phase-4 figure module, and it is the one whose E2E run produced the article. For the
Phase 1–3 figure module the Reproducibility copy (`082d7afcaf76…`) is an older draft, so the Fase 3
notebook copy (`278b0e291933…`) is canonical: it is the one the English labels were written against.

### Variants present in the five notebooks

`legacy/extracted/SOURCES.json` lists every occurrence; the 12-character prefixes differ, so the
copies are **not** byte-identical between notebooks:

| Module | Fase 1 nb | Fase 2 nb | Fase 3 nb | Fase 4 nb | Reproducibility nb |
|---|---|---|---|---|---|
| `c17_fase1` | `073e77a65ebd` (cell 4) | `073e77a65ebd` (4) | `073e77a65ebd` (4) | `073e77a65ebd` (4) | `d1ca9c437ca4` (11) **canonical** |
| `c17_fase2` | — | `0d53cd18b4c7` (5) | — | — | `9df9f2d0382d` (13) **canonical** |
| `c17_graficos` | — | — | `278b0e291933` (6) **canonical** | `b65325b997bb` (5) | `082d7afcaf76` (15) |
| `c17_fase3` | — | — | `6abcf67629d6` (7) | — | `a81699e855e0` (17) **canonical** |
| `c17_graficos_f4` | — | — | — | `cab5820d53c9` (6) | `f4f5ed67c6ef` (19) **canonical** |
| `c17_fase4` | — | — | — | `0e20b9fde93e` (7) | `dd6a0c650f57` (21) **canonical** |

The earlier phase notebooks carry the versions of the submission, the Reproducibility notebook the
corrected evaluation (Route C). This package reproduces the corrected evaluation, hence the
canonical choice. Nothing was merged from two variants of the same module.

## Every change made to the canonical copies

No algorithmic change, no reordering of computations, no re-tuning. Only what the step layout and
the Colab contract require:

1. **Module name and import style.** `import c17_fase1_v01 as f1` → `import c17_integrity as f1`;
   the `sys.path.insert(0, Path(__file__).parent)` hack removed (the step scripts and
   `colab_run.py` put `experiments/` and `experiments/src/` on `sys.path`). The figure module is
   imported as `c17_figures`, and the Phase-4 figure module as `c17_figures_stats`.
2. **Output root passed in.** `VERSION` becomes the step folder name (`01_integrity`,
   `02_boosted_trees`, `03_deep_models`, `04_statistics`); `--salida` defaults to `outputs/steps`
   instead of `salidas_C17_RutaC`, and `Config.dir_salida` follows. Cross-phase paths now read
   `raiz / "02_boosted_trees"`, `raiz / "03_deep_models"`, `raiz / "01_integrity"`.
3. **Stable one-folder-per-step layout.** The legacy suffixes `_rapido`, `_dep{N}` and `_B{N}` were
   removed from the output folder name (they still appear in the log and in `config_entorno.json`).
   Without this, a smoke run would write to a folder the next step does not read. Smoke and full
   share one folder; the runtime keeps them apart by fingerprint.
4. **Input file name.** `localizar_csv` candidate `IGP_EstacionEMA_data_2018_2025.csv` →
   `huayao_hourly_2018_2025.csv` (the same bytes under the paper's name, verified by SHA-256).
5. **Progress emission.** `from _progress import prog`, then one call per real work unit:
   `antileak`/`reference` (step 01), `model`/`predict` (step 02), `epoch <network>` (step 03),
   `bootstrap` (step 04), `figure` (step 05). No computation moved.
6. **English figure labels.** In `c17_figures.py` every title, axis label, legend, caption, month
   abbreviation and figure file name was translated (`Fig01_serie_y_particion` →
   `Fig01_series_and_split`, `figuras_C17_fases1-3.pdf` → `figures_C17_steps1_3.pdf`, the `_datos.csv`
   suffix → `_data.csv`, the `figures/` output folder). Spanish identifiers (`Escritor`, `guardar`,
   `cuadernillo`, `etq`, `letra`, `MESES_ES`, `tramos`, …) are untouched, as required. Residual Spanish
   captions in `c17_figures_stats.py` were translated too, and its booklet footer now reads `booklet`.
7. **English output file names in the tables.** Folder `tablas` → `tables`; `T1_metricas_puntuales_IC`
   → `T1_point_metrics_CI`, and likewise T2–T8 and `tables_step04.xlsx`. Table *content* stays Spanish
   (manuscript captions and column headers are not file names).
8. **Header note.** Each module gains a three-line English header saying which step it is and what
   changed. The Spanish methodology docstrings below it are untouched: they are the record of the
   method and the glossary of the identifiers.
9. **LaTeX provenance comment.** `% Generado por c17_fase4_v01.py` → `% Generated by
   src/c17_statistics.py` (a comment inside the generated `.tex`, not part of any table).

## What was verified, not changed

- All six canonical hashes were recomputed from `legacy/extracted/` **and** from the corresponding
  `%%writefile` cell of the original notebook: 12/12 match.
- The MarkItDown conversion of the five notebooks (`legacy/converted/`) contains every code cell and
  every `%%writefile` body byte for byte, except that runs of blank lines collapse to one blank line
  (a Markdown formatting normalisation, no code loss). No complementary `nbconvert` step was needed.
