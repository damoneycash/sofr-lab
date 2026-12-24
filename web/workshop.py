"""Atelier : évalue un modèle simple choisi par le visiteur, dans un processus séparé qu'on peut tuer à l'échéance.

Lancé par le serveur : python -m web.workshop <panel.pkl>, réglages en JSON sur stdin, résultat en JSON sur stdout.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

MODELS = ("ridge", "huber", "trees")  # noms et descriptions : web/static/i18n, clés lab.model.<nom>
STRENGTH = {"faible": 0, "moyenne": 1, "forte": 2}


def run(panel_path: Path, config: dict, timeout: int) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "FRED_API_KEY"} | {
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-m", "web.workshop", str(panel_path)], input=json.dumps(config), capture_output=True,
                       encoding="utf-8", timeout=timeout, cwd=Path(__file__).resolve().parents[1], env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return json.loads(p.stdout.splitlines()[-1])


def dataset(panel) -> dict:
    """Panel en colonnes, pour l'entraînement dans le navigateur (web/static/train.js)."""
    import numpy as np

    from sofr_lab.panel import ANCHOR, FEATURE_GROUPS, FEATURES, TARGET, Y

    def col(c):
        return [float(f"{v:.12g}") if np.isfinite(v) else None for v in panel[c].astype(float)]

    return {"groups": FEATURE_GROUPS, "date": [str(d.date()) for d in panel.index], "target": col(TARGET), "anchor": col(ANCHOR),
            "y": col(Y), "change": col("sofr_change_bp"), "columns": {c: col(c) for c in FEATURES}}


def _method(cfg: dict):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import HuberRegressor, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from sofr_lab.evaluation import Method
    from sofr_lab.panel import FEATURE_GROUPS, Y

    cols = [c for g in cfg["groups"] for c in FEATURE_GROUPS[g]]
    k = STRENGTH[cfg["regularisation"]]

    class Workshop(Method):
        name, label = "atelier", "Votre modèle"
        refit_every = 63 if cfg["model"] != "ridge" else 21

        def _new(self):
            if cfg["model"] == "trees":
                return HistGradientBoostingRegressor(loss="absolute_error", max_iter=80, learning_rate=.06, max_depth=3,
                                                     min_samples_leaf=[15, 30, 60][k], l2_regularization=[0, 5, 30][k], random_state=0)
            m = Ridge(alpha=[10, 300, 3000][k]) if cfg["model"] == "ridge" else HuberRegressor(alpha=[.1, 10, 100][k], epsilon=1.35, max_iter=200)
            return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), m)

        def _fit(self, t):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Les sauts extrêmes sont bornés à l'entraînement ; l'évaluation, elle, reste sur les vraies valeurs.
                return self._new().fit(t[cols].astype(float), t[Y].clip(-15, 15))

        def fit(self, train):
            t = train[train[Y].notna()]
            if cfg["years"]:
                t = t.tail(252 * cfg["years"])
            cut = max(len(t) - 125, len(t) // 2)   # intervalle : résidus d'un bloc récent jamais vu par ce premier ajustement
            res = t[Y].iloc[cut:] - self._fit(t.iloc[:cut]).predict(t[cols].iloc[cut:].astype(float))
            self.q, self.model = np.quantile(res, [.1, .9]), self._fit(t)
            return self

        def predict(self, X, history):
            b = self.model.predict(X[cols].astype(float))
            return pd.DataFrame({"pred_bp": b, "lo_bp": np.minimum(b + self.q[0], b), "hi_bp": np.maximum(b + self.q[1], b)}, index=X.index)

    return Workshop


def main() -> None:
    import numpy as np
    import pandas as pd

    from sofr_lab.evaluation import TEST, VALID, metrics, walk_forward
    from sofr_lab.panel import ANCHOR, TARGET, Y

    from .catalog import clean

    cfg, panel = json.load(sys.stdin), pd.read_pickle(sys.argv[1])
    factory, out, frames = _method(cfg), {"windows": {}}, []
    for w, span in (("valid", VALID), ("test", TEST)):
        r = walk_forward(factory, panel, *span)
        out["windows"][w] = metrics(r)
        frames.append(r.assign(window=w))
    r = pd.concat(frames)
    gain = ((r["anchor"] - r["actual"]).abs() - (r["pred"] - r["actual"]).abs()) * 100
    out["replay"] = {"date": [str(d.date()) for d in r.index], "window": r["window"].tolist(), "gain_cum_bp": gain.cumsum().round(3).tolist()}
    if np.isnan(panel[TARGET].iloc[-1]):
        known, x = panel[panel[TARGET].notna() & panel[ANCHOR].notna()], panel.iloc[-1:].copy()
        x[[TARGET, Y, "sofr_change_bp"]] = np.nan
        q, a = factory().fit(known).predict(x, known).iloc[0], float(x[ANCHOR].iloc[0])
        out["forecast"] = {"target_date": str(x.index[0].date()), "prev": float(known[TARGET].iloc[-1]),
                           **{k: round(a + float(q[f"{k}_bp"]) / 100, 5) for k in ("pred", "lo", "hi")}}
    print(json.dumps(clean(out), allow_nan=False))


if __name__ == "__main__":
    main()
