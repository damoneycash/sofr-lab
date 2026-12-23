"""Modèles à état et apprentissage en ligne, filtres écrits en numpy.

- `kalman_local` : l'écart SOFR-IORB est la somme d'un niveau local (marche aléatoire), d'une composante
  passagère AR(1) et d'effets calendaires / Trésor dont les coefficients dérivent dans le temps ;
- `kalman_tvp`   : régression directe de l'écart à l'ancre, coefficients variables (facteur d'oubli) ;
- `kalman_dma`   : moyenne dynamique de plusieurs filtres, pondérés par leurs erreurs récentes.

Robustesse commune : bruit d'observation proportionnel à une volatilité récente estimée en ligne, et poids de
Huber sur l'innovation (une surprise énorme déplace peu l'état). Aucune statistique n'est calculée sur l'avenir :
les échelles des variables sont des constantes économiques fixes. Le filtre lit chaque jour passé une seule fois.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import Method

# variable du filtre -> (colonne du panel, échelle fixe, borne en unités d'échelle)
_SCALED = {
    "gap20": ("sofr_gap_med20", 5), "gap5": ("sofr_gap_ma5", 5), "chg1": ("sofr_chg1", 5),
    "ms_rev": ("after_month_end_reversal", 5), "coup": ("settle_coupons", 100), "net": ("net_settle", 100),
    "next": ("net_settle_next1", 100), "bills": ("net_bills", 50), "p75": ("sofr_p75_gap", 5),
    "p25": ("sofr_p25_gap", 5), "p99": ("sofr_p99_gap", 20), "tgcr": ("sofr_tgcr", 5), "effr": ("sofr_effr", 20),
    "rrpchg": ("rrp_chg", 100), "srf": ("srf_bn", 10),
}
CALENDAR = ["me", "qe", "ms", "pre_me", "mid", "tax"]
TREASURY = ["coup", "net", "bills", "next"]
SPREADS = ["p75", "p25", "p99", "tgcr"]
LOCAL_BASE = CALENDAR + TREASURY + SPREADS
LOCAL_FULL = LOCAL_BASE + ["rrpchg", "effr", "d2", "srf"]
TVP_BASE = ["const", "gap20", "gap5", "chg1", "ms_rev", "d2"] + CALENDAR + TREASURY
TVP_FULL = TVP_BASE + SPREADS + ["effr"]
LABELS = {"const": "constante", "gap20": "écart à la médiane 20 j (5 pb)", "gap5": "écart à la moyenne 5 j (5 pb)",
          "chg1": "variation de la veille (5 pb)", "ms_rev": "reflux après fin de mois (5 pb)", "d2": "2e au 4e jour du mois",
          "me": "fin de mois", "qe": "fin de trimestre (en plus)", "ms": "premier jour du mois",
          "pre_me": "1 ou 2 jours avant fin de mois", "mid": "règlement de mi-mois", "tax": "date fiscale",
          "coup": "coupons réglés (100 Md$)", "net": "règlement net (100 Md$)", "bills": "bons nets (50 Md$)",
          "next": "règlement net du lendemain (100 Md$)", "p75": "écart P75 (5 pb)", "p25": "écart P25 (5 pb)",
          "p99": "écart P99 (20 pb)", "tgcr": "SOFR-TGCR (5 pb)", "effr": "SOFR-EFFR (20 pb)",
          "rrpchg": "variation ON RRP (100 Md$)", "srf": "SRF utilisée (10 Md$)"}


def design(p: pd.DataFrame) -> pd.DataFrame:
    """Variables du filtre. Une donnée absente vaut 0 : elle est neutre."""
    c = {k: p[k].to_numpy(float) for k in ("month_end", "quarter_end", "month_start", "bdays_to_month_end", "bday_of_month",
                                           "mid_month_settle", "tax_date")}
    f = {"const": np.ones(len(p)), "me": c["month_end"], "qe": c["quarter_end"], "ms": c["month_start"],
         "pre_me": (c["bdays_to_month_end"] >= 1) & (c["bdays_to_month_end"] <= 2),
         "d2": (c["bday_of_month"] >= 2) & (c["bday_of_month"] <= 4), "mid": c["mid_month_settle"], "tax": c["tax_date"]}
    for k, (col, scale) in _SCALED.items():
        f[k] = np.clip(np.nan_to_num(p[col].to_numpy(float), nan=0.0) / scale, -3, 3)
    return pd.DataFrame({k: v.astype(float) for k, v in f.items()}, index=p.index)


class _Scale:
    """Volatilité récente des innovations, en pb : moyenne exponentielle des |erreurs|, écrêtées à 4 échelles."""

    def __init__(self, decay=.93, start=2.0, floor=.4):
        self.decay, self.s, self.floor = decay, start, floor

    def update(self, e):
        self.s = max(self.floor, self.decay * self.s + (1 - self.decay) * 1.25 * min(abs(e), 4 * self.s))


class LocalLevelFilter:
    """x = niveau + passager + c'b + bruit ; x = écart SOFR-IORB. Prévision de y = x - x(veille)."""

    def __init__(self, cols, phi=.8, q_level=.05, q_trans=1.0, r=.2, r_month_end=1.0, prior=.5, half_life=500, huber=3.0):
        d = len(cols) + 2
        self.cols, self.r, self.r_me, self.k = cols, r, r_month_end, huber
        ab = .5 ** (1 / half_life)                       # les coefficients reviennent très lentement vers 0
        self.a = np.r_[1.0, phi, np.full(d - 2, ab)]
        self.q = np.r_[q_level, q_trans, np.full(d - 2, (1 - ab * ab) * prior)]
        self.C, self.b = np.diag(np.r_[10.0, 1.0, np.full(d - 2, prior)]), np.zeros(d)
        self.A, self.scale, self.started = np.outer(self.a, self.a), _Scale(), False

    def _x(self, z):
        return np.r_[1.0, 1.0, z]

    def forecast(self, z, lag):
        if not self.started:
            return 0.0
        return float(self._x(z) @ (self.a * self.b)) - lag

    def update(self, z, lag, y, month_end):
        if not self.started:
            self.b[0], self.started = lag, True
        s2, x = self.scale.s ** 2, self._x(z)
        b, C = self.a * self.b, self.C * self.A + np.diag(self.q) * s2
        e = y - (x @ b - lag)
        Cx = C @ x
        h = x @ Cx + (self.r + self.r_me * month_end) * s2
        w = min(1.0, self.k / max(abs(e) / np.sqrt(h), 1e-9))    # Huber : variance d'observation gonflée si aberrant
        K = Cx * w / h
        C = C - np.outer(K, Cx)
        self.b, self.C = b + K * e, (C + C.T) / 2
        self.scale.update(e)

    def coef(self):
        return self.b.copy(), np.sqrt(np.diag(self.C))


class ForgettingRegression:
    """y / s = x'b, oubli exponentiel et rappel constant vers 0 (forme d'information du filtre de Kalman)."""

    def __init__(self, cols, lam=.99, ridge=5.0, huber=1.0):
        d = len(cols)
        self.cols, self.lam, self.k = cols, lam, huber
        self.G, self.h, self.L, self.b = np.zeros((d, d)), np.zeros(d), np.eye(d) * ridge, np.zeros(d)
        self.scale = _Scale()

    def forecast(self, z, lag):
        return float(z @ self.b) * self.scale.s

    def update(self, z, lag, y, month_end):
        s = self.scale.s
        e = y - self.forecast(z, lag)
        w = min(1.0, self.k / max(abs(e / s), 1e-9))
        self.G = self.lam * self.G + w * np.outer(z, z)
        self.h = self.lam * self.h + w * z * (y / s)
        self.b = np.linalg.solve(self.G + self.L, self.h)
        self.scale.update(e)

    def coef(self):
        s = self.scale.s
        return self.b * s, np.sqrt(np.diag(np.linalg.inv(self.G + self.L))) * s


class ZeroFilter:
    """Expert « ancre » : prévoit 0."""
    cols: list = []

    def forecast(self, z, lag):
        return 0.0

    def update(self, z, lag, y, month_end):
        pass


class _Online(Method):
    """Boucle commune : mise à jour jour par jour, combinaison des experts, intervalles calibrés sur les erreurs passées."""
    family = "modèles à état"
    refit_every, step = 21, 1
    alpha, eta = .99, 1.0                 # oubli des poids et force de l'apprentissage (DMA)
    window, min_obs = 250, 60             # erreurs passées gardées par classe de jour pour l'intervalle
    rounding = True
    trace = False                         # garder coefficients et poids (notebooks)

    def experts(self) -> dict:
        raise NotImplementedError

    def fit(self, train):
        ex = self.experts()
        self.names, self.filters = list(ex), list(ex.values())
        self.logw = np.zeros(len(ex))
        self.scale, self.err, self.last, self.log = _Scale(), {0: [], 1: []}, None, []
        self._absorb(train)
        return self

    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        w = w / w.sum() + 1e-4                            # un expert oublié peut toujours revenir
        return w / w.sum()

    def _prepare(self, p):
        D = design(p)
        A, pos = D.to_numpy(), {c: i for i, c in enumerate(D.columns)}
        lag = np.nan_to_num(p["sofr_lag1_iorb"].to_numpy(float), nan=0.0)
        tense = ((p["bdays_to_month_end"].to_numpy() <= 3) | (p["bday_of_month"].to_numpy() <= 3)
                 | (p["mid_month_settle"].to_numpy() == 1) | (p["settle_coupons"].to_numpy(float) > 0)).astype(int)
        return [A[:, np.array([pos[c] for c in f.cols], int)] for f in self.filters], lag, tense, p["month_end"].to_numpy(float)

    def _point(self, f):
        v = float(self.weights() @ f)
        return float(np.round(v)) + 0.0 if self.rounding else v

    def _forecasts(self, Z, lag, i):
        return np.array([m.forecast(z[i], lag[i]) for m, z in zip(self.filters, Z)])

    def _absorb(self, rows):
        """Lit les jours nouveaux, une seule fois chacun."""
        if self.last is not None:
            rows = rows.iloc[rows.index.searchsorted(self.last, side="right"):]
        rows = rows[rows["y_bp"].notna()]
        if rows.empty:
            return
        Z, lag, tense, me = self._prepare(rows)
        y = rows["y_bp"].to_numpy(float)
        for i in range(len(rows)):
            f = self._forecasts(Z, lag, i)
            pred = self._point(f)
            q = self.err[tense[i]]
            q.append((y[i] - pred) / self.scale.s)
            del q[:-self.window]
            self.logw = self.alpha * np.log(self.weights()) - self.eta * np.minimum(np.abs(f - y[i]) / self.scale.s, 5)
            for m, z in zip(self.filters, Z):
                m.update(z[i], lag[i], y[i], me[i])
            self.scale.update(y[i] - pred)
            if self.trace:
                self.log.append((rows.index[i], pred, f, self.weights(), [m.coef() if m.cols else None for m in self.filters]))
        self.last = rows.index[-1]

    def predict(self, X, history):
        self._absorb(history)
        Z, lag, tense, _ = self._prepare(X)
        out = []
        for i in range(len(X)):
            pred = self._point(self._forecasts(Z, lag, i))
            e = self.err[tense[i]]
            if len(e) < self.min_obs:
                e = self.err[0] + self.err[1]
            lo, hi = (np.quantile(e, [.1, .9]) * self.scale.s) if e else (-2.0, 2.0)
            lo, hi = min(pred, pred + lo), max(pred, pred + hi)
            out.append((pred, np.round(lo), np.round(hi)) if self.rounding else (pred, lo, hi))
        return pd.DataFrame(out, columns=["pred_bp", "lo_bp", "hi_bp"], index=X.index)


class KalmanLocal(_Online):
    name, label = "kalman_local", "Kalman, niveau local"
    description = ("Filtre de Kalman robuste : niveau local de l'écart SOFR-IORB, composante passagère, effets calendaires "
                   "et règlements du Trésor dont l'ampleur évolue chaque jour.")

    def experts(self):
        return {"local": LocalLevelFilter(LOCAL_FULL)}


class KalmanTVP(_Online):
    name, label = "kalman_tvp", "Régression à coefficients variables"
    description = "Régression de l'écart à l'ancre avec facteur d'oubli : les coefficients s'adaptent au régime de liquidité."

    def experts(self):
        return {"tvp": ForgettingRegression(TVP_FULL)}


class KalmanDMA(_Online):
    name, label = "kalman_dma", "Moyenne dynamique de filtres"
    description = ("Dix filtres (niveau local, coefficients variables, ancre) combinés ; les poids suivent chaque jour "
                   "leurs erreurs récentes.")

    def experts(self):
        return {"ancre": ZeroFilter(), "local": LocalLevelFilter(LOCAL_BASE), "local complet": LocalLevelFilter(LOCAL_FULL),
                "local rapide": LocalLevelFilter(LOCAL_FULL, phi=.6), "local lent": LocalLevelFilter(LOCAL_FULL, phi=.95),
                "local calendrier": LocalLevelFilter(CALENDAR + TREASURY),
                "TVP 0,98": ForgettingRegression(TVP_FULL, lam=.98), "TVP 0,99": ForgettingRegression(TVP_FULL, lam=.99),
                "TVP 0,995": ForgettingRegression(TVP_FULL, lam=.995), "TVP court": ForgettingRegression(TVP_BASE, lam=.99)}


METHODS = [KalmanLocal, KalmanTVP, KalmanDMA]
