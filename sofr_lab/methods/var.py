"""Systèmes multivariés : VAR et VECM robustes sur SOFR, TGCR, BGCR et EFFR, en écart à l'IORB.

État z(J-1) = (SOFR, TGCR, BGCR, EFFR) - IORB, en pb, lu dans le panel (toutes ces colonnes sont datées de J-1).
    dz(J) / s(J) = alpha * ect(J-1) + somme_i Gamma_i dz(J-i) + B w(J) + erreur
- s(J) : volatilité récente du SOFR, connue en J-1 : un choc de 5 pb ne veut pas dire la même chose en 2021 et en 2019 ;
- ect : écarts d'équilibre (SOFR-TGCR, SOFR-EFFR, SOFR-IORB), recentrés sur leur médiane récente car l'équilibre se
  déplace avec les réserves ; ou vecteurs estimés par Johansen ;
- w(J) : calendrier, règlements du Trésor, opérations de la Fed, connus avant 16h30 le jour J ;
- estimation robuste avec réduction vers zéro (esprit « Minnesota » : la prévision nulle est le point de départ).
La cible y_bp est la première composante de dz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import Method
from .linear import GROUPS, WARMUP, design, recent_scale, robust_linear

RATES = ("sofr", "tgcr", "bgcr", "effr")
EXOG = {k: tuple(GROUPS[k]) for k in ("calendrier", "tresor", "fed", "regime", "interactions")}


def state(d: pd.DataFrame) -> pd.DataFrame:
    """Taux en écart à l'IORB, en pb. La ligne J contient les valeurs de J-1."""
    return pd.DataFrame({"sofr": d["sofr_lag1_iorb"], "tgcr": d["tgcr_iorb"], "bgcr": d["tgcr_iorb"] + d["bgcr_tgcr"],
                         "effr": d["effr_iorb"]}, index=d.index)


def changes(d: pd.DataFrame) -> pd.DataFrame:
    """dz(J) placé à la ligne J : la dernière ligne n'est connue que pour le SOFR (NaN ailleurs)."""
    y = state(d).diff().shift(-1)
    y["sofr"] = d["y_bp"]
    return y


def is_event(d: pd.DataFrame) -> np.ndarray:
    return ((d["bdays_to_month_end"] <= 1) | (d["bday_of_month"] <= 3) | (d["settle_coupons"] > 0)).to_numpy()


class RobustForecast(Method):
    """Socle : normalisation, bornes, arrondi et intervalle calibré sur des erreurs hors échantillon du passé.

    Les sous-classes définissent `inputs(d)` -> (variables, échelle), `estimate(train)` -> paramètres et
    `raw(params, d)` -> prévision en pb avant arrondi, une valeur par ligne de d, sans jamais lire la cible.
    """
    refit_every = 21
    step = 21
    scale_halflife = 15
    memory = 500             # demi-vie des poids d'apprentissage, en séances
    l2 = 0.05
    delta = 1.0              # Huber, en unités d'échelle
    y_clip, x_clip = 8.0, 4.0
    shrink = 1.0
    rounding = True
    calib = 500

    def scale(self, d):
        return recent_scale(d, self.scale_halflife)

    @staticmethod
    def location(F):
        """Médiane et écart interquartile ; les variables rares (indicatrices) ne sont pas centrées."""
        med, q = F.median(), F.quantile(.75) - F.quantile(.25)
        rare, sd = q < 1e-9, F.std().replace(0, 1.0).fillna(1.0)
        iqr = (q / 1.349).where(~rare, 1.0)
        return med.fillna(0.0), iqr.where(rare | (iqr > .1 * sd), sd)

    def standardize(self, F, loc):
        Z = ((F - loc[0]) / loc[1]).clip(-self.x_clip, self.x_clip).fillna(0.0)
        return np.column_stack([np.ones(len(Z)), Z.to_numpy(float)])

    def weights(self, s):
        return 0.5 ** (np.arange(len(s))[::-1] / self.memory) * s      # la perte est comptée en pb

    def post(self, raw):
        bp = self.shrink * raw
        return np.round(bp) + 0.0 if self.rounding else bp

    def fit(self, train):
        cut = len(train) - self.calib
        past = train.iloc[:cut] if cut > 250 else train
        held = train.iloc[-self.calib:]
        bp = self.post(self.raw(self.estimate(past), train)[-len(held):])
        res = ((held["y_bp"] - bp) / self.scale(train).loc[held.index]).to_numpy()
        ok, ev = np.isfinite(res), is_event(held)
        self.q = {k: np.quantile(res[ok & (ev == k)] if (ok & (ev == k)).sum() >= 30 else res[ok], [.1, .9]) for k in (False, True)}
        self.params = self.estimate(train)
        return self

    def predict(self, X, history):
        d = pd.concat([history.tail(WARMUP), X])
        raw, s = self.raw(self.params, d)[-len(X):], self.scale(d).loc[X.index].to_numpy()
        bp = self.post(raw)
        q = np.array([self.q[bool(k)] for k in is_event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": np.minimum(bp, bp + q[:, 0] * s), "hi_bp": np.maximum(bp, bp + q[:, 1] * s),
                             "raw_bp": raw}, index=X.index)


class RobustVAR(RobustForecast):
    family = "système multivarié"
    ect = "spreads"          # none : VAR en différences ; spreads : équilibres imposés ; johansen : estimés
    center = 60              # fenêtre (séances) de la médiane qui définit l'équilibre
    lags = 2
    rates = ("sofr", "tgcr", "effr")          # BGCR = TGCR plus de 90 % des jours : redondant
    exog = tuple(EXOG)
    loss = "huber"           # huber : équation par équation ; student : poids communs au système
    nu = 4.0
    pool = 0.0               # part de l'information tirée du facteur repo commun (moyenne SOFR/TGCR)
    rank = 2                 # Johansen
    window = 750             # Johansen

    # --- variables --------------------------------------------------------------------------------------
    def inputs(self, d, beta=None):
        s = self.scale(d)
        z = state(d)[list(self.rates)]
        F = pd.DataFrame(index=d.index)
        if self.ect == "spreads":
            eq = pd.DataFrame({f"ect_sofr_{r}": z["sofr"] - z[r] for r in self.rates if r != "sofr"})
            eq["ect_sofr_iorb"] = z["sofr"]
        elif self.ect == "johansen":
            eq = pd.DataFrame(z.clip(-40, 40).to_numpy() @ beta, index=d.index, columns=[f"ect_{i + 1}" for i in range(beta.shape[1])])
        else:
            eq = pd.DataFrame(index=d.index)
        for c in eq:
            F[c] = (eq[c] - eq[c].rolling(self.center, min_periods=20).median()) / s
        dz = z.diff()
        for i in range(self.lags):
            for r in self.rates:
                F[f"d_{r}_{i + 1}"] = dz[r].shift(i) / s
        if self.exog:
            W = design(d, s)
            F = F.join(W[[c for g in self.exog for c in EXOG[g]]])
        return F, s

    def johansen(self, train):
        from statsmodels.tsa.vector_ar.vecm import coint_johansen
        z = state(train)[list(self.rates)].dropna().tail(self.window).clip(-40, 40)
        v = np.real(coint_johansen(z.to_numpy(), 0, max(self.lags, 1)).evec[:, :self.rank])
        return v / np.abs(v).max(axis=0)

    # --- estimation -------------------------------------------------------------------------------------
    def estimate(self, train):
        beta = self.johansen(train) if self.ect == "johansen" else None
        F, s = self.inputs(train, beta)
        Y = changes(train)[list(self.rates)]
        ok = train["y_bp"].notna().to_numpy() & (np.arange(len(train)) >= 20)
        F, s, Y = F[ok], s[ok].to_numpy(), Y[ok]
        loc = self.location(F)
        Z, V = self.standardize(F, loc), (Y.to_numpy(float) / s[:, None]).clip(-self.y_clip, self.y_clip)
        w, pen = self.weights(s), np.r_[0.1, np.ones(F.shape[1])]
        known = np.isfinite(V).all(axis=1)           # la dernière ligne n'a que le SOFR
        if self.loss == "student":
            B = self._student(Z[known], V[known], w[known], pen)
        else:
            B = np.column_stack([robust_linear(Z[k], V[k, j], w[k], self.l2, 0.0, self.delta, pen)
                                 for j in range(V.shape[1]) for k in [np.isfinite(V[:, j])]])
        if self.pool:
            f = V[:, [0, self.rates.index("tgcr")]].mean(axis=1)
            b0 = robust_linear(Z[known], f[known], w[known], self.l2, 0.0, self.delta, pen)
            B[:, 0] = b0 + robust_linear(Z, V[:, 0] - Z @ b0, w, self.l2 / (1 - self.pool), 0.0, self.delta, pen)
        return {"beta": beta, "loc": loc, "B": B, "cols": list(F.columns)}

    def _student(self, Z, V, w, pen, n_iter=25):
        """Student multivariée par moindres carrés repondérés : un jour aberrant l'est pour tout le système."""
        w, k = w / w.sum(), V.shape[1]
        v = np.ones(len(V))
        for _ in range(n_iter):
            Zw = Z * (w * v)[:, None]
            B = np.linalg.solve(Zw.T @ Z + np.diag(self.l2 * pen + 1e-9), Zw.T @ V)
            E = V - Z @ B
            S = (E * (w * v)[:, None]).T @ E + 1e-3 * np.eye(k)
            v = (self.nu + k) / (self.nu + np.einsum("ij,jk,ik->i", E, np.linalg.inv(S), E))
        return B

    def raw(self, m, d):
        F, s = self.inputs(d, m["beta"])
        return self.standardize(F, m["loc"]) @ m["B"][:, 0] * s.to_numpy()

    def coefficients(self) -> pd.DataFrame:
        """Une colonne par équation, en unités de volatilité pour un écart-type robuste (ou l'indicatrice)."""
        return pd.DataFrame(self.params["B"][1:], index=self.params["cols"], columns=self.rates)


class VecmRobust(RobustVAR):
    name, label = "var_vecm", "VECM robuste (SOFR, TGCR, EFFR)"
    description = ("Système à correction d'erreur sur les taux au jour le jour en écart à l'IORB : retour vers les écarts "
                   "d'équilibre récents, calendrier, Trésor et opérations de la Fed. Arrondi au pb.")
    pool, memory = 0.5, 250


METHODS = [VecmRobust]
