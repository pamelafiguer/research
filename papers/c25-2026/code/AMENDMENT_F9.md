# Amendment F9 — secondary out-of-sample evaluation with unit conversion

Written 2026-11-30T00:06:02Z, after the freeze of 2026-11-29T23:04:52Z and BEFORE any score of
the frozen forecasts was computed.

Situation. The frozen forecasts (stage 29) count modality records (one record per modality of a
complaint; source file Base_datos_DenunciasViolenciaMujer_Marzo2026.csv). The only files published
after March 2026 (Base_Datos_ViolenciaDenunciaMujer_Mayo2026.csv, extracted to May 2026, and
DATASET_Viol_Cont_Muj_Ene_2018_a_Jul_2026.csv, extracted to July 2026) count complaints, without
modality. Type-group and cell levels cannot be scored; the primary comparison of F8 (cells and
departments) is therefore not possible and stays pending until a modality file is published.

Rule (fixed before scoring):
1. Targets: July 2026 extraction (the latest). Months April, May and June 2026 (h = 1-3) are the
   secondary evaluation; July 2026 (h = 4), the last month of its extraction and therefore
   incomplete (May 2026 rose 11 % between the May and July extractions), is a sensitivity only.
2. Conversion to modality records, per department d: r_d = complaints (July extraction) /
   modality records (training hierarchy) summed over January 2022 - December 2025, months that
   were complete in both files; national r = the same ratio for the country. Converted target =
   complaints / r_d. Sensitivity: r_d +/- 2 standard deviations of its monthly ratio.
3. Levels: national and the 25 departments. Scores: CRPS from the 99 stored quantiles, coverage of
   the stored 80/95 % ranges, every method and reconciliation; the comparison ens_select vs each rule
   at departments, h = 1-3, with share of departments better and an exact binomial test.
4. Labelled "secondary, converted-unit, out-of-sample" (the months were published before the
   freeze but were not used to build or tune anything), never "prospective".
