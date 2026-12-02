# assets

`peru_departments.json` — boundaries of Peru's 25 first-level units (24 departments
with Lima as one unit, plus Callao) as GeoJSON (WGS84), copied unmodified from
`peru_departamental_simple.geojson` of https://github.com/juaneladio/peru-geojson
(commit 3213eeb1bbe537f88dead45a2aadaa276fa9451d), licensed under the Mozilla Public
License 2.0 (https://mozilla.org/MPL/2.0/). Property `NOMBDEP` holds the department
name, `FIRST_IDDP` its two-digit ubigeo. Used only by stage 16 to draw choropleth
maps; the units match the 25 territorial units of the cases and of
`population_total.csv`. The `.json` extension lets `paper_drive_sync.py` upload it.
