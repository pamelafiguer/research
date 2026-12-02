"""Generate evidence-linked Spanish manuscript update notes from this run."""
import pandas as pd
import _common as C


def write_update():
    steps=C.STEPS
    met=pd.read_csv(steps/'12_forecast_models/metrics.csv')
    tests=pd.read_csv(steps/'14_statistical_inference/forecast_tests.csv')
    conf=pd.read_csv(steps/'13_forecast_uncertainty/conformal_cells.csv')
    ann=pd.read_csv(steps/'13_forecast_uncertainty/annual_coverage.csv')
    reconciliation=pd.read_csv(steps/'13_forecast_uncertainty/annual_reconciliation.csv')
    select=pd.read_csv(steps/'13_forecast_uncertainty/selection_audit.csv')
    absence=pd.read_csv(steps/'08_recording_intensity/absence_priority_sensitivity.csv')
    fs=pd.read_csv(steps/'12_forecast_models/absence_sensitivity.csv')
    legacy=pd.read_csv(steps/'15_manuscript_audit/manuscript_vs_pipeline.csv')
    status={"mode":C.MODE,"manuscript_status":"requires_author_review",
            "results_citable":C.MODE=='full',"manuscript_updated_automatically":False,
            "annual_coverage_empirical":f'{int(ann.observed_in_block.sum())}/{len(ann)}',
            "annual_95pct_guarantee":False,"association_inference":"descriptive_only",
            "absence_policy":"assumed zeros; sensitivity exported; no official absence=zero rule verified",
            "availability":"retrospective single-vintage simulation; release delays not verified",
            "scope":"registered cases against women AND family-group members; not unique victims",
            "code_revision":"A2-restored-base-selection-calibration-absence",
            "scope_note":"This synthesis covers stages 01-17 only; the separate trajectory question is answered by stage 23."}
    text=["ACTUALIZACIÓN DEL MANUSCRITO — RESULTADOS DE ESTA EJECUCIÓN",f"Modo: {C.MODE}",
          "No reemplaza la revisión y redacción de los autores. No modifica el manuscrito original.",
          "Una ejecución smoke valida funcionamiento; sus cifras no deben citarse.","",
          "Método: estratificación con tasas por 100 000 habitantes; pronóstico de CONTEOS mensuales.",
          "H1: elegir método en 2023 con entrenamiento hasta 2022; reajustar hasta 2023; calibrar 2024; evaluar 2025.",
          "Anual Y: elegir con objetivos <= Y-2, calibrar Y-1, comprobar Y; si no hay selección anterior, usar la referencia declarada.",
          "Son simulaciones retrospectivas: la fecha del hecho no demuestra disponibilidad del registro en tiempo real.","",
          "PRONÓSTICO (MAE: casos por departamento, modalidad y mes)"]
    year=C.CONFIG['split']['test_year']
    for proto,period in [('H1',str(year)),('MS',f'origin {year-1}-12')]:
        sub=met[(met.protocol==proto)&(met.period==period)]
        learner=sub[sub.kind=='model'].sort_values('mae').iloc[0]
        baseline=sub[sub.kind=='baseline'].sort_values('mae').iloc[0]
        result=tests[(tests.protocol==proto)&(tests.learner==learner.method)&(tests.baseline==baseline.method)].iloc[0]
        text.append(f"{proto}: mejor aprendiz {learner.method}, MAE {learner.mae:.4f}; mejor referencia {baseline.method}, MAE {baseline.mae:.4f}. Decisión de esa comparación: {result.decision}; p Holm={result.p_holm:.6g}.")
    text += ["MS resume conjuntamente los horizontes 1 a 12; no es una evaluación exclusiva del mes 12.",
             "Los mejores de esta tabla se identifican retrospectivamente; la selección operativa está en selection_audit.csv.",
             "No detectar una diferencia no demuestra equivalencia ni superioridad.","","INTERVALOS",conf.to_string(index=False),"",
             "Cobertura anual comprobada en subtotales elegibles:",ann[['target_year','method','observed','block_low','block_high','observed_in_block']].to_string(index=False),
             "La cobertura es empírica; no hay garantía operacional del 95%. Conservar los fallos de cobertura como resultados.","",
             "UNIVERSO Y CASOS EXCLUIDOS",reconciliation.to_string(index=False),"",
             "SELECCIÓN Y CALIBRACIÓN",select.to_string(index=False),"",
             "AUSENCIAS",f"Jaccard medio de prioridades al incluir ceros supuestos: {absence.groupby('year').jaccard_year.first().mean():.4f}.",
             "No se confirmó documentalmente que toda ausencia sea cero. El análisis principal usa un supuesto explícito.",
             "Comparación predictiva en las MISMAS observaciones para ambos tratamientos:",fs.to_string(index=False),"",
             "ASOCIACIONES Y EXPLICACIÓN",
             "Cramér V y cambios de pseudo-R2 son descriptivos: se retiraron p-valores que ignoraban dependencia temporal o penalización.",
             "SHAP explica el modelo sustituto de las etiquetas de clustering; no demuestra causas de violencia ni explica por sí solo los modelos de pronóstico.","",
             "REEMPLAZO DE CIFRAS DEL MANUSCRITO",
             "La tabla adjunta conserva las cifras originales como referencia y exporta los valores de esta ejecución; discrepancia no equivale automáticamente a error de código.",
             "Fuentes: outputs/steps/12_forecast_models, 13_forecast_uncertainty, 14_statistical_inference y 15_manuscript_audit."]
    paths=[(C.RAG/'actualizacion_manuscrito_ES.txt', 'Spanish evidence-linked update notes, not a silently rewritten manuscript'),
           (C.RAG/'revision_status.json','remaining limitations and manuscript status'),
           (C.RAG/'tabla_actualizacion_manuscrito.csv','original manuscript figures versus this run')]
    C.write_text(paths[0][0], '\n'.join(text)+'\n')
    C.write_json(status,paths[1][0]); C.write_table(legacy,paths[2][0])
    return paths
