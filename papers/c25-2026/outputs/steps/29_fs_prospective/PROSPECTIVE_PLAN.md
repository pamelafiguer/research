# Prospective evaluation plan (amendment F8)

Frozen on 2026-11-30T01:59:08+00:00 (full run).
Origin 2026-03; targets 2026-04 to 2027-03.

1. When the official file covers at least April-December 2026, run stages 01-02 and 24 with the
   new file and `hierarchy.end` set to its last complete month (evaluation code unchanged).
2. Run `python tools/evaluate_prospective.py --frozen <this folder>/frozen_forecasts.parquet
   --counts <new run>/steps/24_fs_hierarchy/hierarchy_counts.parquet --out <folder>`.
   It checks the SHA-256 of the frozen file against protocol_freeze.json before scoring.
3. Primary comparison (fixed before any of these months was published): ens_select vs every rule, CRPS at horizons 1-3 and 4-9, cells and departments.
   Reported as the relative CRPS and the share of series where ens_select beats each rule, with an
   exact binomial test (one origin: no Diebold-Mariano). Everything else is secondary.
4. Report every method and reconciliation, whatever the outcome.
