"""Ce qui accompagne la prévision : probabilités de sens, loi au pb, signal et explications.

Rien n'est propre à une méthode : on regarde ce que chacune sait donner (p_down/p_stable/p_up, distribution, explain,
analogues). Une explication qui échoue est simplement absente, elle n'empêche jamais la prévision.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from sofr_lab.panel import ANCHOR, TARGET

log = logging.getLogger("web.insight")
SENSES = ("down", "stable", "up")
CONTEXT = 300  # séances de contexte données aux explications


def _finite(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def probabilities(model, q: pd.Series, row: pd.DataFrame, known: pd.DataFrame, fc: dict) -> dict:
    """Probabilités par rapport au dernier fixing publié et, si possible, loi au pb près."""
    p = [_finite(q.get(f"p_{s}")) for s in SENSES]
    if any(v is None or v < -1e-9 for v in p) or not .98 <= sum(p) <= 1.02:
        return {}
    p = np.array(p) / sum(p)
    out = {"proba": {s: round(float(v), 4) for s, v in zip(SENSES, p)}}
    if not hasattr(model, "distribution"):
        return out
    try:
        w = np.asarray(model.distribution(row.copy(), known.copy()), float)[0]
        if w.ndim != 1 or len(w) % 2 == 0 or not np.isfinite(w).all() or (w < -1e-9).any():
            raise ValueError("loi inattendue")
        w = w / w.sum()
        # La loi porte sur l'écart à l'ancre ; on la décale pour parler de variation depuis le dernier fixing.
        move = np.arange(len(w)) - len(w) // 2 + int(round((fc["anchor"] - fc["prev"]) * 100))
        own = np.array([w[move < 0].sum(), w[move == 0].sum(), w[move > 0].sum()])
        if np.abs(own - p).max() > .02:
            raise ValueError("loi et probabilités incohérentes")
        keep = np.flatnonzero(w >= .005)
        a, b = keep.min(), keep.max()
        out["distribution"] = {"change_bp": [int(m) for m in move[a:b + 1]], "p": [round(float(v), 4) for v in w[a:b + 1]],
                               "below": round(float(w[:a].sum()), 4), "above": round(float(w[b + 1:].sum()), 4)}
    except Exception as exc:
        log.warning("loi au pb indisponible : %s", exc)
    return out


def signal_rule(selection: dict | None) -> dict | None:
    """Règle du signal, écrite par le bilan dans selection.json. Les taux sont acceptés en fraction ou en %."""
    s = (selection or {}).get("signal")
    if not isinstance(s, dict) or not s.get("method"):
        return None
    rate = lambda k: None if (v := _finite(s.get(k))) is None else v / 100 if v > 1 else v
    t = rate("threshold")
    if t is None or not 1 / 3 < t <= 1:
        return None
    count = lambda k: None if (v := _finite(s.get(k))) is None else int(v)
    return {"method": s["method"], "threshold": t, "hit_rate_test": rate("hit_rate_test"), "coverage_test": rate("coverage_test"),
            "n_test": count("n_test"), "hits_test": count("hits_test")}


def is_strong(proba: dict | None, rule: dict | None, d_iorb_bp: float) -> bool:
    return bool(proba and rule and abs(d_iorb_bp) < 1e-9 and max(proba.values()) >= rule["threshold"])


def direction_block(fc: dict, selection: dict | None) -> dict | None:
    """Méthode qui donne les probabilités affichées : la championne si elle le peut, sinon la première retenue qui le peut."""
    able = [m for m in fc["methods"] if m.get("proba") and m["pred"] is not None]
    if not able:
        return None
    champion = (selection or {}).get("champion")
    m = next((x for x in able if x["name"] == champion), able[0])
    out = {"name": m["name"], "label": m["label"], "proba": m["proba"], "distribution": m.get("distribution"),
           "policy_move": abs(fc["d_iorb_bp"]) > 1e-9, "signal": None}
    rule = signal_rule(selection)
    src = next((x for x in able if rule and x["name"] == rule["method"]), None)
    # Les taux de réussite passés supposent des données complètes.
    if src and not fc["policy_stale"] and not fc["degraded"] and is_strong(src["proba"], rule, fc["d_iorb_bp"]):
        sense = max(src["proba"], key=src["proba"].get)
        out["signal"] = {**rule, "label": src["label"], "sense": sense, "p": src["proba"][sense]}
    return out


def _parts(model, m: dict, fc: dict, known: pd.DataFrame, row: pd.DataFrame) -> dict | None:
    """explain(d) : colonnes en pb. Celles dont la somme redonne la prévision sont les contributions, le reste du contexte."""
    d = pd.concat([known.tail(CONTEXT), row])
    e = {str(k): v for k, x in model.explain(d).iloc[-1].items() if (v := _finite(x)) is not None}
    q = model.predict(row.copy(), known.copy()).iloc[0]
    pred = float(q["pred_bp"])
    raw = _finite(q.get("raw_bp"))
    raw = pred if raw is None else raw
    names, total = list(e), 0.0
    for k, n in enumerate(names, 1):
        total += e[n]
        if k >= 2 and abs(total - raw) < .01:
            extra = [{"name": "_iorb", "bp": fc["d_iorb_bp"]}] if abs(fc["d_iorb_bp"]) > 1e-9 else []
            return {"kind": "parts", "name": m["name"], "label": m["label"], "change_bp": m["change_bp"],
                    "parts": extra + [{"name": n, "bp": round(e[n], 3)} for n in names[:k]], "raw_bp": round(raw + fc["d_iorb_bp"], 3),
                    "context": [{"name": n, "value": round(e[n], 3)} for n in names[k:]]}
    raise ValueError("la décomposition ne redonne pas la prévision")


FLAGS = ("year_end", "quarter_end", "month_end", "quarter_start", "month_start", "mid_month_settle", "tax_date")


def _tags(r: pd.Series) -> list[str]:
    on = [f for f in FLAGS if r.get(f) == 1]
    drop = {"quarter_end": {"year_end"}, "month_end": {"quarter_end", "year_end"}, "month_start": {"quarter_start"}}
    on = [f for f in on if not drop.get(f, set()) & set(on)]
    if (r.get("settle_coupons") or 0) > 0:
        on.append("coupons")
    if abs(r.get("d_iorb") or 0) > 1e-9:
        on.append("policy")
    return on


def _analogues(model, m: dict, fc: dict, panel: pd.DataFrame, known: pd.DataFrame, row: pd.DataFrame, n: int = 8) -> dict | None:
    a = model.analogues(row.copy(), known.copy(), n)
    a = a[a.index.isin(known.index)].head(n)
    if a.empty:
        return None
    weight = next((c for c in a.columns if "poids" in str(c)), None)
    days = []
    for d in a.index:
        r = panel.loc[d]
        days.append({"date": str(d.date()), "weight_pct": None if weight is None else _finite(round(float(a.at[d, weight]), 2)),
                     "sofr": float(r[TARGET]), "change_bp": round(float(r["sofr_change_bp"]), 2),
                     "surprise_bp": round(float((r[TARGET] - r[ANCHOR]) * 100), 2), "tags": _tags(r)})
    return {"kind": "analogues", "name": m["name"], "label": m["label"], "change_bp": m["change_bp"], "days": days, "today_tags": _tags(row.iloc[0])}


def explain(models: dict, fc: dict, panel: pd.DataFrame, known: pd.DataFrame, row: pd.DataFrame) -> list[dict]:
    out = []
    for attr, build in (("explain", lambda mo, m: _parts(mo, m, fc, known, row)), ("analogues", lambda mo, m: _analogues(mo, m, fc, panel, known, row))):
        for m in fc["methods"]:
            model = (models.get(m["name"]) or (None, None))[1]
            if m["pred"] is None or not hasattr(model, attr):
                continue
            try:
                if block := build(model, m):
                    out.append(block)
                    break
            except Exception as exc:
                log.warning("explication de %s indisponible : %s", m["name"], exc)
    return out
