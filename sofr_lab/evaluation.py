"""Protocole commun : identique pour toutes les méthodes, donc résultats comparables.

VALID  2022-01-03 -> 2025-02-19 : choix des réglages et des méthodes.
TEST   2025-02-20 -> 2026-11-10 : confirmation (période déjà consultée dans l'ancien projet).
FRESH  2026-11-12 -> dernier fixing : jamais vue auparavant, courte donc indicative.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from .panel import ANCHOR, FEATURES, TARGET, Y
from .sources import ROOT

RESULTS = ROOT / "results"
VALID = ("2022-01-03", "2025-02-19")
TEST = ("2025-02-20", "2026-11-10")
FRESH = ("2026-11-12", "2100-01-01")
WINDOWS = {"valid": VALID, "test": TEST, "fresh": FRESH}


class Method:
    """Interface commune, utilisée par les notebooks ET par le site en production.

    fit(train)   : lignes strictement antérieures aux dates à prévoir (cible connue).
    predict(X, history) : X = lignes à prévoir, SANS cible ; history = toutes les lignes
                   antérieures à la première ligne de X, cible connue (pour les modèles récursifs).
    Renvoie un DataFrame indexé comme X avec `pred_bp` (écart à l'ancre, en pb) et,
    si possible, `lo_bp` / `hi_bp` (intervalle à 80 %).
    """
    name = "method"
    label = "Méthode"
    family = "autre"
    description = ""
    refit_every = 21          # nombre de fixings entre deux réentraînements
    step = 21                 # taille des blocs de prévision ; 1 si le modèle met son état à jour chaque jour

    def fit(self, train: pd.DataFrame) -> "Method":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def walk_forward(factory: Callable[[], Method], panel: pd.DataFrame, start: str, end: str,
                 train_start: str | None = None, verbose: bool = False) -> pd.DataFrame:
    """Prévisions hors échantillon. Le modèle ne reçoit jamais la cible des lignes à prévoir."""
    data = panel[panel[TARGET].notna() & panel[ANCHOR].notna()]
    if train_start:
        data = data.loc[train_start:]
    lo, hi = data.index.searchsorted(pd.Timestamp(start)), data.index.searchsorted(pd.Timestamp(end), side="right")
    hidden = [TARGET, Y, "sofr_change_bp"]
    out, model, since = [], None, 0
    i = lo
    while i < hi:
        if model is None or since >= model.refit_every:
            model = factory()
            model.fit(data.iloc[:i].copy())
            since = 0
        n = min(model.step, model.refit_every - since, hi - i)
        X = data.iloc[i:i + n].copy()
        # Variables autorégressives : chaque ligne J n'utilise que J-1 et avant, déjà garanti par le panel.
        X[hidden] = np.nan
        q = model.predict(X, data.iloc[:i].copy())
        q = q.reindex(X.index)
        if q["pred_bp"].isna().any():
            raise ValueError(f"prévision manquante à partir du {X.index[0].date()}")
        out.append(q)
        i += n
        since += n
        if verbose:
            print(X.index[0].date(), flush=True)
    r = pd.concat(out)
    d = data.loc[r.index]
    r["actual"], r["anchor"] = d[TARGET], d[ANCHOR]
    r["prev"] = (d[TARGET] - d["sofr_change_bp"] / 100).round(6)
    r["pred"] = r["anchor"] + r["pred_bp"] / 100
    for c in ("lo", "hi"):
        r[c] = r["anchor"] + r[f"{c}_bp"] / 100 if f"{c}_bp" in r else np.nan
    return r


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """Diebold-Mariano, variance Newey-West. Gain > 0 : A meilleur que B."""
    d = np.asarray(loss_b, float) - np.asarray(loss_a, float)
    n, m = len(d), d.mean()
    e = d - m
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, min(lag, n - 1) + 1))
    if v <= 0:
        return float(m), float("nan")
    return float(m), float(2 * stats.t.sf(abs(m / np.sqrt(v / n)), n - 1))


def direction(bp: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    bp = np.round(np.asarray(bp, float), 6)
    return np.where(bp >= threshold, 1, np.where(bp <= -threshold, -1, 0))


def metrics(r: pd.DataFrame) -> dict:
    a, p, prev, anc = (r[c].to_numpy(float) for c in ("actual", "pred", "prev", "anchor"))
    e = (p - a) * 100
    ae, naive, anch = np.abs(e), np.abs(prev - a) * 100, np.abs(anc - a) * 100
    da, dp = direction((a - prev) * 100), direction((p - prev) * 100)
    move = da != 0
    g1, p1 = dm_test(ae, naive)
    g2, p2 = dm_test(ae, anch)
    m = {"n": len(r), "mae": ae.mean(), "rmse": np.sqrt((e ** 2).mean()), "medae": np.median(ae), "p90": np.quantile(ae, .9),
         "bias": e.mean(), "mae_persistence": naive.mean(), "mae_anchor": anch.mean(),
         "gain_vs_persistence": g1, "p_vs_persistence": p1, "gain_vs_anchor": g2, "p_vs_anchor": p2,
         "skill_pct": 100 * (1 - ae.mean() / naive.mean()), "within_1bp": 100 * np.mean(ae <= 1.0),
         "dir_acc": 100 * np.mean(da == dp),
         "dir_bal_acc": 100 * np.mean([np.mean(dp[da == k] == k) for k in (-1, 0, 1) if (da == k).any()]),
         "sign_acc_on_moves": 100 * np.mean(np.sign((p - prev)[move]) == da[move]) if move.any() else np.nan}
    if r["lo"].notna().all() and r["hi"].notna().all():
        lo, hi = r["lo"].to_numpy(float), r["hi"].to_numpy(float)
        alpha = .2
        m["cover80"] = 100 * np.mean((a >= lo - 1e-9) & (a <= hi + 1e-9))
        m["width80"] = 100 * np.mean(hi - lo)
        m["interval_score"] = 100 * np.mean((hi - lo) + 2 / alpha * (np.maximum(lo - a, 0) + np.maximum(a - hi, 0)))
    return {k: (int(v) if k == "n" else round(float(v), 4) if np.isfinite(v) else None) for k, v in m.items()}


def evaluate(factory: Callable[[], Method], panel: pd.DataFrame, windows=("valid", "test", "fresh"), save: bool = True,
             notes: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lance le protocole complet et enregistre results/<nom>.csv et .json."""
    m = factory()
    frames, summary = [], {}
    for w in windows:
        r = walk_forward(factory, panel, *WINDOWS[w])
        r.insert(0, "window", w)
        frames.append(r)
        summary[w] = metrics(r)
    pred = pd.concat(frames)
    if save:
        RESULTS.mkdir(exist_ok=True)
        cols = ["window", "actual", "prev", "anchor", "pred", "lo", "hi"]
        pred[cols].round(5).to_csv(RESULTS / f"{m.name}.csv", index_label="date")
        meta = {"name": m.name, "label": m.label, "family": m.family, "description": m.description, "notes": notes,
                "data_through": str(pred.index.max().date()), "metrics": summary}
        (RESULTS / f"{m.name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return pred, pd.DataFrame(summary).T
