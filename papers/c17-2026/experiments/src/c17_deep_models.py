# -*- coding: utf-8 -*-
"""
Step 03_deep_models of the c17-2026 pipeline (was `c17_fase3_v01.py`).
Verbatim methodology and Spanish identifiers; the only changes are the module
name, the output root taken from `--salida`, the figure module name, and
`#PROG` progress emission.

==============================================================================
C17-2026 · Ruta C (Evaluación Corregida) · FASE 3
LSTM y Temporal Fusion Transformer (TFT) con separación estricta
codificador (pasado observado) / decodificador (calendario + climatología)
==============================================================================
Depende de: c17_integrity.py (contexto causal, artefactos, test antifuga).
Lee (si existen) las salidas de la Fase 2 para la tabla comparativa conjunta.
Al final genera las figuras de las fases 1-3 con c17_figures.py.

Entradas (idénticas para entrenamiento e inferencia, vía tensores_desde_contexto)
-------------------------------------------------------------------------------
Codificador, 360 h [t0 - 360 h, t0 - 1 h] (sólo ctx.historia):
  observadas : TT_anom, HR, PP, u, v, T_dep, log1p(RR) con política P2
  máscaras   : falta_registro, falta_RR
  conocidas  : hora_sin, hora_cos, doy_sin, doy_cos, clim_TT
Decodificador, 720 h (fechas válidas; sólo ctx.futuro_conocido):
  conocidas  : hora_sin, hora_cos, doy_sin, doy_cos, clim_TT, h/720
Ninguna observación con ts >= t0 entra en el modelo (escenario C0).
Las entradas continuas se estandarizan con media y desviación del bloque de
entrenamiento; los faltantes se reemplazan por 0 (= media de entrenamiento)
después de estandarizar y quedan señalados por las máscaras. El objetivo
(anomalía térmica estandarizada) nunca se imputa: las horas faltantes se
excluyen de la pérdida.

Modelos (hiperparámetros del manuscrito)
----------------------------------------
LSTM : 2 capas × 64 unidades, dropout 0.20, Adam lr 5e-4, 35 épocas, lote 128.
       Salida directa de 720 valores desde el último estado oculto
       concatenado con (doy_sin, doy_cos) del origen. Pérdida MSE.
TFT  : implementación propia en PyTorch de Lim et al. (2021, IJF 37:1748-1764):
       redes de selección de variables, GRN, codificador-decodificador LSTM,
       atención multicabeza interpretable con máscara causal, salida por
       cuantiles P10/P50/P90 y pérdida cuantílica. Tamaño oculto 16, 2 cabezas,
       dropout 0.1801, Adam lr 1.1e-5, máx. 15 épocas, lote 64. Sin
       covariables estáticas (una estación): el contexto estático es un
       vector aprendido. Los cuantiles se reordenan (rearrangement) al predecir.
TFT_sens_lr : mismos hiperparámetros con lr 1e-3 (sensibilidad declarada; la
       tasa del manuscrito permite ~510 pasos de 1.1e-5 y puede dejar el modelo
       casi en su inicialización).
Selección de época: la de menor pérdida en las 12 ventanas de validación 2024
(nunca 2025). Recorte de gradiente de norma 1.0 (no documentado en el
manuscrito; declarado). Entrenamiento reanudable por época.
==============================================================================
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # determinismo cuBLAS (antes de torch)

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import c17_integrity as f1  # noqa: E402
from _progress import prog  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:  # pragma: no cover
    raise ImportError("La Fase 3 requiere PyTorch: pip install torch") from e

VERSION = "03_deep_models"
VERSION_TENSORES = "tens_v01"

ENC_OBS = ("TT_anom", "HR", "PP", "u", "v", "Tdep", "RR_log1p")
ENC_MASK = ("falta_registro", "falta_RR")
ENC_KNOWN = ("hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT")
ENC_VARS = ENC_OBS + ENC_MASK + ENC_KNOWN
DEC_VARS = ("hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT", "h_rel")
DEC_PERMITIDAS = frozenset({"hora_sin", "hora_cos", "doy_sin", "doy_cos", "clim_TT", "h_rel"})
ESCALADAS = ("TT_anom", "HR", "PP", "u", "v", "Tdep", "RR_log1p", "clim_TT")


# ==============================================================================
# 0. CONFIGURACIÓN
# ==============================================================================
@dataclass(frozen=True)
class ConfigF3:
    contexto_h: int = 360
    paso_origen_h: int = 24
    hora_origen: int = 0
    lookback_inicio_h: int = 720          # primer origen = mismo que la Fase 2
    # LSTM (manuscrito)
    lstm_capas: int = 2
    lstm_unidades: int = 64
    lstm_dropout: float = 0.20
    lstm_lr: float = 5e-4
    lstm_epocas: int = 35
    lstm_lote: int = 128
    # TFT (manuscrito)
    tft_oculto: int = 16
    tft_cabezas: int = 2
    tft_dropout: float = 0.1801
    tft_lr: float = 1.1e-5
    tft_epocas: int = 15
    tft_lote: int = 64
    cuantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)
    # sensibilidad declarada
    tft_lr_sensibilidad: float = 1e-3
    # comunes (no documentados en el manuscrito; declarados)
    clip_grad: float = 1.0
    optimizador: str = "Adam"
    # tests rápidos
    n_muestras_test_det: int = 48


# ==============================================================================
# 1. ESCALADO (sólo entrenamiento) Y TENSORES DESDE EL CONTEXTO
# ==============================================================================
def _calendario(idx: pd.DatetimeIndex) -> Dict[str, np.ndarray]:
    hora = idx.hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    return {"hora_sin": np.sin(2 * np.pi * hora / 24), "hora_cos": np.cos(2 * np.pi * hora / 24),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)}


def _variables_pasadas(hist: pd.DataFrame, malla: pd.DatetimeIndex,
                       art: f1.ArtefactosEntrenamiento) -> Dict[str, np.ndarray]:
    clim = art.lookup("TT", malla)
    tt = hist["TT"].to_numpy(dtype="float64")
    rr = hist["RR"].to_numpy(dtype="float64")
    falta_rr = np.isnan(rr)
    rr_f = np.where(falta_rr, art.lookup("RR", malla), rr)
    v = {"TT_anom": tt - clim, "RR_log1p": np.log1p(rr_f),
         "falta_registro": np.isnan(tt).astype("float64"), "falta_RR": falta_rr.astype("float64"),
         "clim_TT": clim}
    for c in ("HR", "PP", "u", "v", "Tdep"):
        v[c] = hist[c].to_numpy(dtype="float64")
    v.update(_calendario(malla))
    return v


@dataclass(frozen=True)
class Escalas:
    media: Dict[str, float]
    desv: Dict[str, float]
    media_y: float
    desv_y: float

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()


def ajustar_escalas(serie: pd.DataFrame, art: f1.ArtefactosEntrenamiento, cfg: f1.Config) -> Escalas:
    ent = serie.loc[cfg.inicio_entrenamiento:cfg.fin_entrenamiento]
    v = _variables_pasadas(ent, ent.index, art)
    media = {c: float(np.nanmean(v[c])) for c in ESCALADAS}
    desv = {c: float(np.nanstd(v[c])) or 1.0 for c in ESCALADAS}
    return Escalas(media=media, desv=desv, media_y=media["TT_anom"], desv_y=desv["TT_anom"])


def tensores_desde_contexto(ctx: f1.ContextoPronostico, art: f1.ArtefactosEntrenamiento,
                            esc: Escalas, c3: ConfigF3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(enc (L, n_enc), dec (H, n_dec), est (2,)) float32. Única ruta de entrada a las redes."""
    L = c3.contexto_h
    malla = pd.date_range(ctx.origen - pd.Timedelta(hours=L), periods=L, freq="h")
    hist = ctx.historia.reindex(malla)            # filas con ts >= t0 quedan fuera por construcción
    v = _variables_pasadas(hist, malla, art)
    enc = np.empty((L, len(ENC_VARS)), dtype="float64")
    for j, c in enumerate(ENC_VARS):
        x = v[c]
        if c in esc.media:
            x = (x - esc.media[c]) / esc.desv[c]
        enc[:, j] = x
    enc = np.nan_to_num(enc, nan=0.0)
    fut = ctx.futuro_conocido
    H = len(fut)
    dvals = {"hora_sin": fut["hora_sin"].to_numpy(), "hora_cos": fut["hora_cos"].to_numpy(),
             "doy_sin": fut["doy_sin"].to_numpy(), "doy_cos": fut["doy_cos"].to_numpy(),
             "clim_TT": (fut["clim_TT"].to_numpy() - esc.media["clim_TT"]) / esc.desv["clim_TT"],
             "h_rel": np.arange(1, H + 1) / H}
    dec = np.stack([dvals[c] for c in DEC_VARS], axis=1)
    doy0 = ctx.origen.dayofyear
    est = np.array([np.sin(2 * np.pi * doy0 / 365.25), np.cos(2 * np.pi * doy0 / 365.25)])
    return enc.astype("float32"), dec.astype("float32"), est.astype("float32")


def origenes_entrenamiento(cfg: f1.Config, c3: ConfigF3) -> pd.DatetimeIndex:
    ini = pd.Timestamp(cfg.inicio_entrenamiento) + pd.Timedelta(hours=c3.lookback_inicio_h)
    ini = ini.normalize() + pd.Timedelta(hours=c3.hora_origen)
    fin = pd.Timestamp(cfg.fin_entrenamiento) - pd.Timedelta(hours=cfg.horizonte - 1)
    return pd.date_range(ini, fin, freq=f"{c3.paso_origen_h}h")


@dataclass
class Datos:
    enc: np.ndarray
    dec: np.ndarray
    est: np.ndarray
    y: np.ndarray           # anomalía estandarizada (NaN = sin objetivo)
    origenes: List[pd.Timestamp]


def construir_datos(serie: pd.DataFrame, origenes: Sequence[pd.Timestamp], art: f1.ArtefactosEntrenamiento,
                    esc: Escalas, cfg: f1.Config, c3: ConfigF3) -> Datos:
    N, H, L = len(origenes), cfg.horizonte, c3.contexto_h
    enc = np.empty((N, L, len(ENC_VARS)), dtype="float32")
    dec = np.empty((N, H, len(DEC_VARS)), dtype="float32")
    est = np.empty((N, 2), dtype="float32")
    y = np.empty((N, H), dtype="float32")
    for i, t0 in enumerate(origenes):
        ctx = f1.construir_contexto(serie, pd.Timestamp(t0), cfg, art)
        enc[i], dec[i], est[i] = tensores_desde_contexto(ctx, art, esc, c3)
        obs = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
        y[i] = ((obs - ctx.futuro_conocido["clim_TT"].to_numpy()) - esc.media_y) / esc.desv_y
    return Datos(enc, dec, est, y, [pd.Timestamp(o) for o in origenes])


# ==============================================================================
# 2. ARQUITECTURAS
# ==============================================================================
class RedLSTM(nn.Module):
    def __init__(self, n_enc: int, n_est: int, H: int, unidades: int, capas: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_enc, unidades, num_layers=capas, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.salida = nn.Linear(unidades + n_est, H)

    def forward(self, enc, dec, est):
        _, (h, _) = self.lstm(enc)
        return self.salida(self.drop(torch.cat([h[-1], est], dim=1))).unsqueeze(-1)   # (B, H, 1)


class GLU(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return F.glu(self.fc(self.drop(x)), dim=-1)


class AddNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def forward(self, x, saltar):
        return self.norm(x + saltar)


class GRN(nn.Module):
    """Gated Residual Network (Lim et al., 2021, ec. 2-4)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, dropout: float, d_ctx: Optional[int] = None):
        super().__init__()
        self.salto = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(d_ctx, d_hid, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.glu = GLU(d_hid, d_out, dropout)
        self.addnorm = AddNorm(d_out)

    def forward(self, x, c=None):
        a = self.fc1(x)
        if self.ctx is not None and c is not None:
            a = a + self.ctx(c)
        a = self.fc2(F.elu(a))
        return self.addnorm(self.glu(a), self.salto(x))


class VSN(nn.Module):
    """Variable Selection Network: pesos softmax por variable y por paso temporal."""

    def __init__(self, n_vars: int, d: int, dropout: float, d_ctx: int):
        super().__init__()
        self.n, self.d = n_vars, d
        self.W = nn.Parameter(torch.empty(n_vars, d))
        self.b = nn.Parameter(torch.zeros(n_vars, d))
        nn.init.xavier_uniform_(self.W)
        self.grn_pesos = GRN(n_vars * d, d, n_vars, dropout, d_ctx)
        self.grn_var = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])

    def forward(self, x, c):
        emb = x.unsqueeze(-1) * self.W + self.b                      # (B, T, n, d)
        B, T = x.shape[:2]
        pesos = torch.softmax(self.grn_pesos(emb.reshape(B, T, -1), c.unsqueeze(1).expand(B, T, -1)), dim=-1)
        proc = torch.stack([g(emb[:, :, i]) for i, g in enumerate(self.grn_var)], dim=2)   # (B, T, n, d)
        return (pesos.unsqueeze(-1) * proc).sum(dim=2), pesos


class AtencionInterpretable(nn.Module):
    """Atención multicabeza interpretable: valores compartidos, media de cabezas."""

    def __init__(self, d: int, cabezas: int, dropout: float):
        super().__init__()
        self.h = cabezas
        self.dk = d // cabezas
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(cabezas)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(cabezas)])
        self.v = nn.Linear(d, self.dk)
        self.o = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, mascara):
        v = self.v(kv)
        salidas, atenciones = [], []
        for i in range(self.h):
            s = self.q[i](q) @ self.k[i](kv).transpose(1, 2) / math.sqrt(self.dk)
            s = s.masked_fill(mascara, float("-inf"))
            a = torch.softmax(s, dim=-1)
            atenciones.append(a)
            salidas.append(self.drop(a) @ v)
        return self.o(torch.stack(salidas).mean(0)), torch.stack(atenciones).mean(0)


class TFT(nn.Module):
    def __init__(self, n_enc: int, n_dec: int, d: int, cabezas: int, dropout: float, n_q: int):
        super().__init__()
        self.estatico = nn.Parameter(torch.zeros(d))
        self.ctx = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(4)])   # c_s, c_e, c_h, c_c
        self.vsn_enc = VSN(n_enc, d, dropout, d)
        self.vsn_dec = VSN(n_dec, d, dropout, d)
        self.lstm_enc = nn.LSTM(d, d, batch_first=True)
        self.lstm_dec = nn.LSTM(d, d, batch_first=True)
        self.glu_lstm = GLU(d, d, dropout)
        self.an_lstm = AddNorm(d)
        self.enriq = GRN(d, d, d, dropout, d)
        self.atn = AtencionInterpretable(d, cabezas, dropout)
        self.glu_atn = GLU(d, d, dropout)
        self.an_atn = AddNorm(d)
        self.ff = GRN(d, d, d, dropout)
        self.glu_fin = GLU(d, d, 0.0)
        self.an_fin = AddNorm(d)
        self.salida = nn.Linear(d, n_q)
        self._mascaras: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _mascara(self, Te: int, Td: int, dispositivo) -> torch.Tensor:
        clave = (Te, Td, str(dispositivo))
        if clave not in self._mascaras:
            q = torch.arange(Td, device=dispositivo).unsqueeze(1) + Te
            k = torch.arange(Te + Td, device=dispositivo).unsqueeze(0)
            self._mascaras[clave] = (k > q).unsqueeze(0)              # True = prohibido (futuro del decodificador)
        return self._mascaras[clave]

    def forward(self, enc, dec, est, interpretar: bool = False):
        B, Te, Td = enc.shape[0], enc.shape[1], dec.shape[1]
        s = self.estatico.unsqueeze(0).expand(B, -1)
        cs, ce, ch, cc = (g(s) for g in self.ctx)
        xe, we = self.vsn_enc(enc, cs)
        xd, wd = self.vsn_dec(dec, cs)
        he, estado = self.lstm_enc(xe, (ch.unsqueeze(0).contiguous(), cc.unsqueeze(0).contiguous()))
        hd, _ = self.lstm_dec(xd, estado)
        x = torch.cat([xe, xd], dim=1)
        phi = self.an_lstm(self.glu_lstm(torch.cat([he, hd], dim=1)), x)
        theta = self.enriq(phi, ce.unsqueeze(1).expand(B, Te + Td, -1))
        atn, A = self.atn(theta[:, Te:], theta, self._mascara(Te, Td, enc.device))
        delta = self.an_atn(self.glu_atn(atn), theta[:, Te:])
        psi = self.an_fin(self.glu_fin(self.ff(delta)), phi[:, Te:])
        out = self.salida(psi)
        if interpretar:
            return out, {"pesos_enc": we, "pesos_dec": wd, "atencion": A}
        return out


# ==============================================================================
# 3. PÉRDIDAS, ENTRENAMIENTO REANUDABLE Y CACHÉ
# ==============================================================================
def perdida_mse(pred, y, m):
    return (((pred[..., 0] - y) ** 2) * m).sum() / m.sum().clamp_min(1)


def perdida_cuantil(pred, y, m, q: torch.Tensor):
    e = y.unsqueeze(-1) - pred
    pb = torch.maximum(q * e, (q - 1) * e)
    return (pb * m.unsqueeze(-1)).sum() / (m.sum().clamp_min(1) * len(q))


@dataclass
class EspecRed:
    nombre: str
    tipo: str                 # lstm | tft
    lr: float
    epocas: int
    lote: int
    rol: str                  # principal | sensibilidad

    def construir(self, c3: ConfigF3, H: int) -> nn.Module:
        if self.tipo == "lstm":
            return RedLSTM(len(ENC_VARS), 2, H, c3.lstm_unidades, c3.lstm_capas, c3.lstm_dropout)
        return TFT(len(ENC_VARS), len(DEC_VARS), c3.tft_oculto, c3.tft_cabezas, c3.tft_dropout, len(c3.cuantiles))


def _a_torch(d: Datos, idx, disp):
    y = torch.from_numpy(d.y[idx]).to(disp)
    m = (~torch.isnan(y)).float()
    return (torch.from_numpy(d.enc[idx]).to(disp), torch.from_numpy(d.dec[idx]).to(disp),
            torch.from_numpy(d.est[idx]).to(disp), torch.nan_to_num(y, nan=0.0), m)


def _perdida(esp: EspecRed, pred, y, m, qt):
    return perdida_mse(pred, y, m) if esp.tipo == "lstm" else perdida_cuantil(pred, y, m, qt)


def evaluar_perdida(red, esp: EspecRed, d: Datos, disp, qt, esc: Escalas) -> Tuple[float, float]:
    """(pérdida en escala estandarizada, MAE en °C del pronóstico puntual) sobre todas las ventanas."""
    red.eval()
    tot, n, ae, nae = 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(d.y), 16):
            idx = np.arange(i, min(i + 16, len(d.y)))
            e, dd, s, y, m = _a_torch(d, idx, disp)
            p = red(e, dd, s)
            tot += float(_perdida(esp, p, y, m, qt)) * float(m.sum())
            n += float(m.sum())
            punto = p[..., 0] if esp.tipo == "lstm" else p[..., len(qt) // 2]
            ae += float((torch.abs(punto - y) * m).sum()) * esc.desv_y
            nae += float(m.sum())
    return tot / max(n, 1), ae / max(nae, 1)


def clave_red(esp: EspecRed, c3: ConfigF3, sha_csv: str, n_ent: int, disp) -> str:
    texto = json.dumps({"esp": dataclasses.asdict(esp), "c3": dataclasses.asdict(c3), "csv": sha_csv,
                        "tens": VERSION_TENSORES, "enc": ENC_VARS, "dec": DEC_VARS, "n": n_ent,
                        "disp": torch.device(disp).type, "torch": torch.__version__.split("+")[0]},
                       sort_keys=True, default=str)
    return hashlib.sha256(texto.encode()).hexdigest()


def entrenar_red(esp: EspecRed, ent: Datos, val: Datos, esc: Escalas, cfg: f1.Config, c3: ConfigF3,
                 disp, carpeta: Path, sha_csv: str, usar_cache: bool = True,
                 epocas: Optional[int] = None, verbose: bool = True,
                 detener_tras: Optional[int] = None) -> Tuple[nn.Module, pd.DataFrame, Dict[str, object]]:
    """Entrena con selección de época por validación. Guarda estado tras cada época
    (reanudable) y el mejor modelo. detener_tras: sólo para el test de reanudación."""
    epocas = epocas or esp.epocas
    clave = clave_red(esp, c3, sha_csv, len(ent.y), disp) + f"_e{epocas}"
    carpeta.mkdir(parents=True, exist_ok=True)
    p_final, p_estado = carpeta / "modelo_final.pt", carpeta / "estado_entrenamiento.pt"
    qt = torch.tensor(c3.cuantiles, dtype=torch.float32, device=disp)
    H = cfg.horizonte

    if usar_cache and p_final.is_file():
        fin = torch.load(p_final, map_location=disp, weights_only=False)
        if fin.get("clave") == clave:
            red = esp.construir(c3, H).to(disp)
            red.load_state_dict(fin["modelo"])
            red.eval()
            if verbose:
                print(f"  [CACHÉ] {esp.nombre}: época seleccionada {fin['mejor_epoca']}")
            return red, pd.DataFrame(fin["historial"]), {"origen": "caché", **fin["meta"]}

    f1.fijar_semilla(cfg.semilla)
    torch.use_deterministic_algorithms(True, warn_only=True)
    red = esp.construir(c3, H).to(disp)
    opt = torch.optim.Adam(red.parameters(), lr=esp.lr)
    gen = torch.Generator().manual_seed(cfg.semilla)
    hist, mejor, mejor_ep, mejor_estado, ep0 = [], float("inf"), 0, None, 0
    if usar_cache and p_estado.is_file():
        st = torch.load(p_estado, map_location=disp, weights_only=False)
        if st.get("clave") == clave:
            red.load_state_dict(st["modelo"])
            opt.load_state_dict(st["opt"])
            gen.set_state(st["gen"])
            torch.set_rng_state(st["rng"])
            if torch.cuda.is_available() and st.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(st["rng_cuda"])
            hist, mejor, mejor_ep, mejor_estado, ep0 = (st["historial"], st["mejor"], st["mejor_epoca"],
                                                        st["mejor_estado"], st["epoca"])
            if verbose:
                print(f"  [REANUDA] {esp.nombre} desde la época {ep0}")
    n_param = sum(p.numel() for p in red.parameters())
    N = len(ent.y)
    t_ini = time.perf_counter()
    for ep in range(ep0 + 1, epocas + 1):
        if verbose:
            prog(f"epoch {esp.nombre}", ep, epocas, esp.nombre)
        t = time.perf_counter()
        red.train()
        perm = torch.randperm(N, generator=gen).numpy()
        tot, n = 0.0, 0.0
        for i in range(0, N, esp.lote):
            idx = np.sort(perm[i:i + esp.lote])
            e, dd, s, y, m = _a_torch(ent, idx, disp)
            opt.zero_grad(set_to_none=True)
            loss = _perdida(esp, red(e, dd, s), y, m, qt)
            loss.backward()
            nn.utils.clip_grad_norm_(red.parameters(), c3.clip_grad)
            opt.step()
            tot += float(loss) * float(m.sum())
            n += float(m.sum())
        perd_val, mae_val = evaluar_perdida(red, esp, val, disp, qt, esc)
        hist.append({"epoca": ep, "perdida_ent": tot / n, "perdida_val": perd_val, "MAE_val_C": mae_val,
                     "segundos": round(time.perf_counter() - t, 2)})
        if perd_val < mejor:
            mejor, mejor_ep = perd_val, ep
            mejor_estado = {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}
        if verbose:
            print(f"    {esp.nombre} época {ep:2d}/{epocas}: pérdida ent {tot / n:.5f} · val {perd_val:.5f} · "
                  f"MAE val {mae_val:.4f} °C · {hist[-1]['segundos']:.1f} s{'  ★' if mejor_ep == ep else ''}")
        torch.save({"clave": clave, "modelo": red.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                    "rng": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "historial": hist, "mejor": mejor, "mejor_epoca": mejor_ep, "mejor_estado": mejor_estado,
                    "epoca": ep}, p_estado)
        if detener_tras is not None and ep >= detener_tras:
            return red, pd.DataFrame(hist), {"origen": "interrumpido", "epoca": ep}
    red.load_state_dict(mejor_estado)
    red.eval()
    meta = {"mejor_epoca": mejor_ep, "mejor_perdida_val": mejor, "n_parametros": n_param,
            "segundos_entrenamiento": round(time.perf_counter() - t_ini, 1), "lr": esp.lr,
            "epocas": epocas, "lote": esp.lote, "dispositivo": str(disp)}
    torch.save({"clave": clave, "modelo": red.state_dict(), "historial": hist, "mejor_epoca": mejor_ep,
                "meta": meta}, p_final)
    return red, pd.DataFrame(hist), {"origen": "entrenado", **meta}


# ==============================================================================
# 4. ENVOLTURA CON LA INTERFAZ DE LA FASE 1
# ==============================================================================
class ModeloRed(f1.ModeloPronostico):
    def __init__(self, nombre: str, red: nn.Module, tipo: str, art, esc: Escalas, c3: ConfigF3, disp):
        self.nombre, self.red, self.tipo = nombre, red, tipo
        self.art, self.esc, self.c3, self.disp = art, esc, c3, disp
        self.red.eval()

    def _salida(self, ctx: f1.ContextoPronostico) -> np.ndarray:
        enc, dec, est = tensores_desde_contexto(ctx, self.art, self.esc, self.c3)
        with torch.no_grad():
            p = self.red(torch.from_numpy(enc)[None].to(self.disp), torch.from_numpy(dec)[None].to(self.disp),
                         torch.from_numpy(est)[None].to(self.disp))
        z = p[0].double().cpu().numpy()                                       # (H, n_q)
        clim = ctx.futuro_conocido["clim_TT"].to_numpy(dtype="float64")[:, None]
        return clim + self.esc.media_y + self.esc.desv_y * z

    def predict_cuantiles(self, ctx: f1.ContextoPronostico) -> Tuple[np.ndarray, np.ndarray]:
        """(cuantiles reordenados (H, n_q), proporción de horas con cruce antes de reordenar)."""
        q = self._salida(ctx)
        cruce = float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1))) if q.shape[1] > 1 else 0.0
        return np.sort(q, axis=1), cruce

    def predict(self, ctx: f1.ContextoPronostico) -> np.ndarray:
        q = self._salida(ctx)
        return q[:, 0] if q.shape[1] == 1 else np.sort(q, axis=1)[:, q.shape[1] // 2]


# ==============================================================================
# 5. EVALUACIÓN PUNTUAL Y PROBABILÍSTICA
# ==============================================================================
def tabla_metricas(pred: pd.DataFrame, escala: float, cfg: f1.Config) -> pd.DataFrame:
    """MAE, RMSE, MBE, MASE agregados sobre todas las horas válidas (idéntica a la Fase 2)."""
    filas = []
    for (mod, conj), g in pred.groupby(["modelo", "conjunto"], sort=False):
        for tramo in ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]:
            s = g if tramo == "global" else g[g["tramo"] == tramo]
            r = f1.metricas_puntuales(s["y"].to_numpy(), s["yhat"].to_numpy(), escala)
            filas.append({"modelo": mod, "conjunto": conj, "tramo": tramo, **r})
    return pd.DataFrame(filas)


def mae_por_ventana(pred: pd.DataFrame) -> pd.DataFrame:
    e = (pred["yhat"] - pred["y"]).abs()
    return (pred.assign(ae=e).dropna(subset=["ae"])
            .groupby(["modelo", "conjunto", "ventana_k", "origen_t0"])["ae"].mean()
            .rename("MAE").reset_index())


def predecir_ventanas(modelo: ModeloRed, serie, art, cfg, manifiestos) -> Tuple[pd.DataFrame, float]:
    filas, cruces = [], []
    h = np.arange(1, cfg.horizonte + 1)
    tramos = f1.tramo_de(h, cfg)
    for conjunto, (vent, _) in manifiestos.items():
        for _, w in vent.iterrows():
            t0 = pd.Timestamp(w["origen_t0"])
            ctx = f1.construir_contexto(serie, t0, cfg, art)
            y = serie["TT"].reindex(ctx.fechas_validas).to_numpy(dtype="float64")
            d = {"modelo": modelo.nombre, "conjunto": conjunto, "calendario": w["calendario"], "split": w["split"],
                 "ventana_k": int(w["ventana_k"]), "origen_t0": t0, "h": h, "tramo": tramos,
                 "fecha_valida": ctx.fechas_validas, "y": y}
            if modelo.tipo == "tft":
                q, cr = modelo.predict_cuantiles(ctx)
                cruces.append(cr)
                d.update({"yhat": q[:, 1], "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]})
            else:
                d.update({"yhat": modelo.predict(ctx), "q10": np.nan, "q50": np.nan, "q90": np.nan})
            filas.append(pd.DataFrame(d))
    return pd.concat(filas, ignore_index=True), (float(np.mean(cruces)) if cruces else 0.0)


def metricas_probabilisticas(pred: pd.DataFrame, cfg: f1.Config, cuantiles=(0.1, 0.5, 0.9)) -> pd.DataFrame:
    filas = []
    tft = pred.dropna(subset=["q10"])
    for (mod, conj), g in tft.groupby(["modelo", "conjunto"], sort=False):
        for tramo in ["global"] + [f"{a:03d}-{b:03d}" for a, b in cfg.tramos_horizonte]:
            s = g if tramo == "global" else g[g["tramo"] == tramo]
            s = s.dropna(subset=["y"])
            y = s["y"].to_numpy()
            fila = {"modelo": mod, "conjunto": conj, "tramo": tramo, "n": int(len(y)),
                    "nominal_P10_P90": cuantiles[2] - cuantiles[0],
                    "PICP": float(np.mean((y >= s["q10"]) & (y <= s["q90"]))),
                    "MPIW": float(np.mean(s["q90"] - s["q10"])),
                    "frac_bajo_P10": float(np.mean(y < s["q10"])), "frac_sobre_P90": float(np.mean(y > s["q90"]))}
            ql = []
            for q, c in zip(cuantiles, ("q10", "q50", "q90")):
                e = y - s[c].to_numpy()
                v = float(np.mean(np.maximum(q * e, (q - 1) * e)))
                fila[f"QL_{c}"] = v
                ql.append(v)
            fila["QL_media"] = float(np.mean(ql))
            filas.append(fila)
    return pd.DataFrame(filas)


def interpretabilidad_tft(modelo: ModeloRed, serie, art, cfg, vent: pd.DataFrame
                          ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pesos medios de selección de variables (codificador/decodificador) y atención media
    por rezago respecto de t0, sobre las ventanas dadas."""
    we_l, wd_l, at_l = [], [], []
    L = modelo.c3.contexto_h
    for _, w in vent.iterrows():
        ctx = f1.construir_contexto(serie, pd.Timestamp(w["origen_t0"]), cfg, art)
        enc, dec, est = tensores_desde_contexto(ctx, art, modelo.esc, modelo.c3)
        with torch.no_grad():
            _, info = modelo.red(torch.from_numpy(enc)[None].to(modelo.disp), torch.from_numpy(dec)[None].to(modelo.disp),
                                 torch.from_numpy(est)[None].to(modelo.disp), interpretar=True)
        we_l.append(info["pesos_enc"][0].mean(0).cpu().numpy())
        wd_l.append(info["pesos_dec"][0].mean(0).cpu().numpy())
        A = info["atencion"][0].cpu().numpy()                    # (H, L + H)
        at_l.append(A[:, :L].mean(0))
    pe = pd.DataFrame({"variable": ENC_VARS, "peso_medio": np.mean(we_l, 0), "bloque": "codificador"})
    pdd = pd.DataFrame({"variable": DEC_VARS, "peso_medio": np.mean(wd_l, 0), "bloque": "decodificador"})
    at = np.mean(at_l, 0)
    ate = pd.DataFrame({"rezago_h": L - np.arange(L), "atencion_media": at})
    return pe, pdd, ate


# ==============================================================================
# 6. PRINCIPAL
# ==============================================================================
def _leer_tabla(ruta_base: Path) -> Optional[pd.DataFrame]:
    for ext in (".parquet", ".csv.gz"):
        p = ruta_base.with_name(ruta_base.name + ext)
        if p.is_file():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p, parse_dates=["origen_t0", "fecha_valida"],
                                                                         float_precision="round_trip")
    return None


class Registro(f1.RegistroTests):
    def omitir(self, codigo, nombre, detalle):
        self.resultados.append({"codigo": codigo, "test": nombre, "estado": "OMITIDO", "detalle": detalle})
        print(f"  [OMITIDO] {codigo} {nombre} · {detalle}")

    @property
    def todos_pasan(self):
        return all(r["estado"] in ("PASA", "OMITIDO") for r in self.resultados)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C17-2026 Ruta C · Fase 3")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--salida", default="outputs/steps")
    ap.add_argument("--sin_sens", action="store_true", help="omite la sensibilidad de lr del TFT")
    ap.add_argument("--sin_cache", action="store_true")
    ap.add_argument("--sin_figuras", action="store_true")
    ap.add_argument("--epocas_max", type=int, default=None, help="sólo depuración: limita épocas")
    ap.add_argument("--cpu", action="store_true", help="fuerza CPU aunque haya GPU")
    args, _ = ap.parse_known_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    f1.T_INICIO_GLOBAL = time.perf_counter()
    cfg, c3 = f1.Config(), ConfigF3()
    crono, reg = f1.Cronometro(), Registro()
    disp = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(os.cpu_count() or 2)
    raiz = Path(args.salida)
    sufijo = f" (debug, max {args.epocas_max} epochs)" if args.epocas_max else ""
    out = raiz / VERSION  # one folder per step: smoke and full share it
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(f"C17-2026 · Ruta C · {VERSION}{sufijo} · dispositivo {disp}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if disp.type == 'cuda' else ''}")
    print("=" * 78)

    with crono.etapa("0. Entorno, datos y artefactos de la Fase 1"):
        estado_semilla = f1.fijar_semilla(cfg.semilla)
        ruta_csv = f1.localizar_csv(args.csv)
        sha_csv = f1.sha256_archivo(ruta_csv)
        df_crudo = f1.leer_csv(ruta_csv)
        serie, _ = f1.preparar_serie(df_crudo, cfg)
        art = f1.ajustar_artefactos_entrenamiento(serie, cfg)
        manifiestos = {
            "validacion_corregido": f1.construir_manifiesto(cfg, serie, "validacion", "corregido"),
            "prueba_corregido": f1.construir_manifiesto(cfg, serie, "prueba", "corregido"),
            "prueba_original": f1.construir_manifiesto(cfg, serie, "prueba", "original")}
        sha_art = f1.sha256_artefactos(art)
        p_f1 = raiz / f1.VERSION / "artefactos_entrenamiento.json"
        if p_f1.is_file():
            sha_f1 = json.loads(p_f1.read_text(encoding="utf-8")).get("sha256_artefactos")
            reg.check("F3-T00", "Artefactos de entrenamiento idénticos a los de la Fase 1", sha_f1 == sha_art,
                      f"{sha_art[:16]}…")
        else:
            reg.omitir("F3-T00", "Artefactos idénticos a la Fase 1", f"no se encontró {p_f1}")
        print(f"  torch {torch.__version__} · hilos {torch.get_num_threads()} · semilla {estado_semilla}")

    with crono.etapa("1. Escalado (sólo entrenamiento) y tensores"):
        esc = ajustar_escalas(serie, art, cfg)
        rng = np.random.default_rng(cfg.semilla)
        corte = pd.Timestamp(cfg.fin_entrenamiento) + pd.Timedelta(hours=1)
        oks = []
        for tipo in ("aleatorio_plausible", "nulos"):
            s2, _ = f1.preparar_serie(f1.corromper_crudo(df_crudo, corte, tipo, art, cfg, rng), cfg)
            oks.append(ajustar_escalas(s2, art, cfg).sha() == esc.sha())
        reg.check("F3-T01", "Escalado ajustado sólo con entrenamiento (hash invariante al corromper 2024-2025)",
                  all(oks), f"sha {esc.sha()[:16]}…")
        reg.check("F3-T02", "Decodificador sólo con calendario, climatología y h; ninguna variable observada",
                  set(DEC_VARS) <= DEC_PERMITIDAS and not (set(DEC_VARS) & set(ENC_OBS + ENC_MASK)),
                  f"decodificador = {list(DEC_VARS)}")
        orig = origenes_entrenamiento(cfg, c3)
        ent = construir_datos(serie, orig, art, esc, cfg, c3)
        v_val, _ = manifiestos["validacion_corregido"]
        val = construir_datos(serie, list(v_val["origen_t0"]), art, esc, cfg, c3)
        fin_ent = pd.Timestamp(cfg.fin_entrenamiento)
        ok = (orig[-1] + pd.Timedelta(hours=cfg.horizonte - 1) <= fin_ent) and bool((orig.hour == c3.hora_origen).all())
        p_f2 = raiz / "02_boosted_trees" / "resumen_matriz_entrenamiento.json"
        detalle = f"{len(orig)} orígenes {orig[0].date()} → {orig[-1].date()} · {int((~np.isnan(ent.y)).sum())} objetivos"
        if p_f2.is_file():
            r2 = json.loads(p_f2.read_text(encoding="utf-8"))
            ok &= (r2["n_origenes"] == len(orig) and pd.Timestamp(r2["primer_origen"]) == orig[0]
                   and pd.Timestamp(r2["ultimo_origen"]) == orig[-1])
            detalle += " · mismos orígenes que la Fase 2"
        reg.check("F3-T03", "Muestras de entrenamiento: objetivos ≤ fin de entrenamiento, orígenes 00:00", ok, detalle)
        print(f"  enc {ent.enc.shape} · dec {ent.dec.shape} · memoria {(ent.enc.nbytes + ent.dec.nbytes) / 2**20:.0f} MB")

    especs = [EspecRed("LSTM", "lstm", c3.lstm_lr, c3.lstm_epocas, c3.lstm_lote, "principal"),
              EspecRed("TFT", "tft", c3.tft_lr, c3.tft_epocas, c3.tft_lote, "principal")]
    if not args.sin_sens:
        especs.append(EspecRed("TFT_sens_lr", "tft", c3.tft_lr_sensibilidad, c3.tft_epocas, c3.tft_lote,
                               "sensibilidad"))

    with crono.etapa("2. Determinismo y reanudación (CPU, subconjunto)"):
        sub = Datos(ent.enc[:c3.n_muestras_test_det], ent.dec[:c3.n_muestras_test_det],
                    ent.est[:c3.n_muestras_test_det], ent.y[:c3.n_muestras_test_det], ent.origenes[:c3.n_muestras_test_det])
        vsub = Datos(val.enc[:2], val.dec[:2], val.est[:2], val.y[:2], val.origenes[:2])
        cpu = torch.device("cpu")
        tmp = out / "tmp_tests"
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        ok_det = True
        for e in especs[:2]:
            ed = dataclasses.replace(e, lote=16)
            pesos = []
            for r in range(2):
                red, _, _ = entrenar_red(ed, sub, vsub, esc, cfg, c3, cpu, tmp / f"det_{e.nombre}_{r}", sha_csv,
                                         usar_cache=False, epocas=1, verbose=False)
                pesos.append(torch.cat([p.detach().flatten() for p in red.state_dict().values()]))
            ok_det &= bool(torch.equal(pesos[0], pesos[1]))
        reg.check("F3-T04", "Dos entrenamientos con semilla 42 dan pesos idénticos bit a bit (LSTM y TFT, CPU)", ok_det)
        el = dataclasses.replace(especs[0], lote=16)
        a, _, _ = entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_a", sha_csv, usar_cache=False,
                               epocas=2, verbose=False)
        entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True, epocas=2,
                     verbose=False, detener_tras=1)
        b, _, _ = entrenar_red(el, sub, vsub, esc, cfg, c3, cpu, tmp / "rea_b", sha_csv, usar_cache=True,
                               epocas=2, verbose=False)
        wa = torch.cat([p.flatten() for p in a.state_dict().values()])
        wb = torch.cat([p.flatten() for p in b.state_dict().values()])
        reg.check("F3-T05", "Reanudar tras interrupción reproduce el entrenamiento continuo (pesos idénticos)",
                  bool(torch.equal(wa, wb)))

    with crono.etapa("3. Entrenamiento LSTM / TFT (selección de época en validación 2024)"):
        redes, historiales, metas = {}, [], []
        for e in especs:
            ep = min(e.epocas, args.epocas_max) if args.epocas_max else None
            red, hist, meta = entrenar_red(e, ent, val, esc, cfg, c3, disp, out / "cache_redes" / e.nombre, sha_csv,
                                           usar_cache=not args.sin_cache, epocas=ep)
            redes[e.nombre] = ModeloRed(e.nombre, red, e.tipo, art, esc, c3, disp)
            historiales.append(hist.assign(modelo=e.nombre))
            metas.append({"modelo": e.nombre, "rol": e.rol, **meta})
            print(f"  → {e.nombre}: época seleccionada {meta['mejor_epoca']} · "
                  f"{meta.get('n_parametros', '—')} parámetros")
        historial = pd.concat(historiales, ignore_index=True)
        metas_df = pd.DataFrame(metas)

    with crono.etapa("4. Predicción de ventanas y métricas"):
        tablas, cruces = [], {}
        for nombre, m in redes.items():
            t, cr = predecir_ventanas(m, serie, art, cfg, manifiestos)
            tablas.append(t)
            cruces[nombre] = cr
        pred3 = pd.concat(tablas, ignore_index=True)
        reg.check("F3-T09", "Cuantiles TFT monótonos tras el reordenamiento (P10 ≤ P50 ≤ P90)",
                  bool(((pred3["q10"] <= pred3["q50"]) & (pred3["q50"] <= pred3["q90"]))[pred3["q10"].notna()].all()),
                  "cruce previo al reordenamiento: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in cruces.items() if k != "LSTM"))
        escala = art.escala_mase["m24"]
        pred2 = _leer_tabla(raiz / "02_boosted_trees" / "predicciones_largas")
        if pred2 is not None:
            pred2 = pred2.assign(q10=np.nan, q50=np.nan, q90=np.nan)
            comb = pd.concat([pred2, pred3], ignore_index=True)
        else:
            print("  [AVISO] No se encontró la salida de la Fase 2: la comparativa sólo incluye las redes")
            comb = pred3
        comb["origen_t0"] = pd.to_datetime(comb["origen_t0"])
        comb["fecha_valida"] = pd.to_datetime(comb["fecha_valida"])
        met = tabla_metricas(comb, escala, cfg)
        mvent = mae_por_ventana(comb)
        prob = metricas_probabilisticas(pred3, cfg, c3.cuantiles)
        g = met[met["tramo"] == "global"].pivot(index="modelo", columns="conjunto", values="MAE")
        print(g.round(4).to_string())
        print(prob[prob["tramo"] == "global"][["modelo", "conjunto", "PICP", "MPIW", "QL_media"]].round(4).to_string(index=False))

    with crono.etapa("5. Interpretabilidad TFT (selección de variables y atención)"):
        v_te, _ = manifiestos["prueba_corregido"]
        interp = []
        for nombre, m in redes.items():
            if m.tipo != "tft":
                continue
            pe, pdd, ate = interpretabilidad_tft(m, serie, art, cfg, v_te)
            interp.append((nombre, pe.assign(modelo=nombre), pdd.assign(modelo=nombre), ate.assign(modelo=nombre)))
        pesos_vsn = pd.concat([pd.concat([x[1], x[2]]) for x in interp], ignore_index=True)
        atencion = pd.concat([x[3] for x in interp], ignore_index=True)

    with crono.etapa("6. Test antifuga de las redes (cadena completa)"):
        orig_eval, vistos = [], set()
        for conj, (vent, _) in manifiestos.items():
            for t0 in vent["origen_t0"]:
                t0 = pd.Timestamp(t0)
                if t0 not in vistos:
                    vistos.add(t0)
                    orig_eval.append((conj, t0))
        tabs = []
        for i, (nombre, m) in enumerate(redes.items()):
            t = f1.verificar_antifuga(df_crudo, orig_eval, m, art, cfg, modo="causal")
            tabs.append(t)
            reg.check(f"F3-T{6 + i:02d}" if i < 3 else f"F3-T1{i}", f"Antifuga {nombre}: 720 predicciones idénticas "
                      f"bajo {len(cfg.corrupciones)} corrupciones × {len(orig_eval)} orígenes",
                      bool(t["predicciones_identicas"].all() and t["prefijo_procesado_identico"].all()),
                      f"{int(t['predicciones_identicas'].sum())}/{len(t)}")
        antifuga = pd.concat(tabs, ignore_index=True)

    with crono.etapa("7. Exportación"):
        ext = ".parquet" if f1.hay_parquet() else ".csv.gz"
        kw = {"index": False} if ext == ".parquet" else {"index": False, "compression": f1.GZIP_DETERMINISTA}
        archivos = [
            f1.guardar(pred3, out / f"predicciones_redes{ext}", **kw),
            f1.guardar(comb, out / f"predicciones_combinadas_fases2_3{ext}", **kw),
            f1.guardar(met, out / "metricas_puntuales_todas.csv", index=False),
            f1.guardar(prob, out / "metricas_probabilisticas_TFT.csv", index=False),
            f1.guardar(mvent, out / "mae_por_ventana_todas.csv", index=False),
            f1.guardar(historial, out / "historial_entrenamiento.csv", index=False),
            f1.guardar(metas_df, out / "redes_entrenadas.csv", index=False),
            f1.guardar(pesos_vsn, out / "tft_pesos_seleccion_variables.csv", index=False),
            f1.guardar(atencion, out / "tft_atencion_por_rezago.csv", index=False),
            f1.guardar(antifuga, out / "test_antifuga_redes.csv", index=False),
            f1.guardar({"escalas": dataclasses.asdict(esc), "sha256": esc.sha(), "enc": list(ENC_VARS),
                        "dec": list(DEC_VARS)}, out / "escalado_entrenamiento.json"),
            f1.guardar({"config_f1": dataclasses.asdict(cfg), "config_f3": dataclasses.asdict(c3),
                        "torch": torch.__version__, "dispositivo": str(disp), "csv_sha256": sha_csv,
                        "artefactos_sha256": sha_art, "semilla": estado_semilla,
                        "epocas_max_depuracion": args.epocas_max}, out / "config_entorno.json"),
        ]

    figuras: List[Path] = []
    if not args.sin_figuras:
        with crono.etapa("8. Figuras de las fases 1-3"):
            import c17_figures as gr
            figuras = gr.generar_todo(raiz=raiz, dir_f3=out, serie=serie, art=art, manifiestos=manifiestos, cfg=cfg)
            reg.check("F3-T10", "Figuras generadas (PNG 300 ppp + PDF vectorial + CSV de datos por figura)",
                      len(figuras) > 0, f"{len([f for f in figuras if f.suffix == '.png'])} figuras")

    tabla_tests = reg.tabla()
    archivos.append(f1.guardar(tabla_tests, out / "tests_resultado.csv", index=False))
    tiempos = crono.tabla()
    archivos.append(f1.guardar(tiempos, out / "tiempos_ejecucion.csv", index=False))
    todos = archivos + figuras
    vol = set(f1.ARCHIVOS_VOLATILES) | {"redes_entrenadas.csv", "historial_entrenamiento.csv"}
    man = {"version": VERSION, "csv_entrada": {"ruta": str(ruta_csv), "sha256": sha_csv},
           "archivos": {str(p.relative_to(out)): {"sha256": f1.sha256_archivo(p), "bytes": p.stat().st_size,
                                                  "volatil": p.name in vol} for p in todos}}
    p_sha = f1.guardar(man, out / "manifiesto_sha256.json")
    zip_path = raiz / f"C17_RutaC_{out.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in todos + [p_sha]:
            z.write(p, arcname=f"{out.name}/{p.relative_to(out)}")
    print(f"[SAVE] {zip_path.name} ({f1.tam_legible(zip_path.stat().st_size)})")
    print("\n" + "=" * 78 + "\nRESUMEN DE TESTS")
    print(tabla_tests[["codigo", "estado", "test"]].to_string(index=False))
    print("\nTIEMPOS\n" + tiempos.to_string(index=False))
    print(f"\n[{'OK' if reg.todos_pasan else 'FALLA'}] "
          f"{'TODOS LOS TESTS PASAN' if reg.todos_pasan else 'HAY TESTS FALLIDOS'}\n" + "=" * 78)
    return 0 if reg.todos_pasan else 1


if __name__ == "__main__":
    codigo = main()
    if "ipykernel" not in sys.modules:
        sys.exit(codigo)
