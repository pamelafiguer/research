"""Sensitivity of territorial priorities to inclusion of assumed-zero cells."""
import numpy as np
import pandas as pd
import _common as C
import _data as D
import _cluster as K


def clustering_sensitivity(states, primary_labels, k, basis, top_n):
    """Refit identical K-Means specification on observed + inferred-zero cells.

    Fit every ceiling and scaling parameter on training years only. k remains
    the declared primary value; this is a sensitivity, not another tuned winner.
    """
    sp = C.CONFIG["split"]
    df = states[states.STATE.isin(["observed", "zero"]) & (states.YEAR <= sp["test_year"])].copy()
    df["LOG_CASOS"] = np.log1p(df.TOTAL_CASOS)
    df["MES_SIN"] = np.sin(2*np.pi*df.MONTH/12)
    df["MES_COS"] = np.cos(2*np.pi*df.MONTH/12)
    for source, dest in [("LOG_CASOS","LOG_CASOS_MAX"),("TASA_100K","TASA_MAX")]:
        ceiling = df[df.YEAR <= sp["train_years"][1]].groupby(["REGION","MODALIDAD"])[source].max().rename(dest)
        df = df.join(ceiling,on=["REGION","MODALIDAD"])
        df[dest] = df[dest].fillna(df[source])
    features = D.feature_names(basis)
    fit = (df.YEAR <= sp["train_years"][1]).to_numpy()
    X = D.standardise(df,features,fit)
    load = C.CONFIG["features"]["load"][basis]
    df["LOAD"] = df[load]
    _, labels = K.fit_predict_kmeans(X[fit], X, k, df.loc[fit,"LOAD"].to_numpy())
    # Labels already ordered by training load; use fixed k-1, even if a year
    # contains no high-cluster cell.
    df["HIGH"] = (labels == k-1).astype(int)
    rows = []
    for year,g in df.groupby("YEAR"):
        old = primary_labels[primary_labels.YEAR==year]
        a = set(K.priority_list(old,old.HIGH.to_numpy(),top_n))
        b = set(K.priority_list(g,g.HIGH.to_numpy(),top_n))
        for reg in sorted(a|b):
            rows.append({"year":int(year),"REGION":reg,"observed_only_priority":reg in a,
                         "with_inferred_zero_priority":reg in b,"jaccard_year":K.jaccard(a,b),
                         "observed_cells":len(old),"with_inferred_zero_cells":len(g),
                         "basis":basis,"status":"assumption sensitivity; inferred zeros not officially confirmed"})
    return pd.DataFrame(rows)
