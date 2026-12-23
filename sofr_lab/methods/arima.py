"""Séries temporelles univariées sur l'écart SOFR-IORB : ARIMA, ARIMAX, lissage exponentiel, intervalle GARCH.

Notations : x(t) = SOFR(t) - IORB(t) en pb. Comme l'ancre retire déjà la variation de l'IORB, y_bp(t) = x(t) - x(t-1).
Un ARIMA(p,1,q) sur x est donc un ARMA(p,q) sur y_bp ; l'ARIMA(0,1,1) est exactement le lissage exponentiel simple.

    y(t) = w(t)'b + u(t),   u(t) = phi(L) u + e(t) + theta(L) e

- w : régresseurs connus avant 16h30 le jour J (calendrier, règlements du Trésor annoncés) ;
- estimation par moindres valeurs absolues lissées des erreurs à un pas (CSS), divisées par une échelle de volatilité
  passée : le modèle vise la médiane et les pics de 2019 ne dominent pas ;
- volatilité GARCH(1,1) à lois de Student, écrite avec scipy (pas de dépendance au paquet `arch`) ;
- tout l'état se recalcule par filtrage causal de `history` : aucune réestimation quotidienne.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

from ..evaluation import Method

COLS = ["y_bp", "sofr_lag1_iorb", "month_end", "quarter_end", "year_end", "month_start", "quarter_start", "mid_month_settle",
        "bday_of_month", "bdays_to_month_end", "settle_coupons", "settle_bills", "net_bills", "net_coupons", "net_settle"]


def regressors(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Régresseurs candidats, tous connus le jour J. Montants en centaines de milliards de dollars."""
    f = {k: d[k].to_numpy(float) for k in ("month_end", "quarter_end", "year_end", "month_start", "quarter_start")}
    f["mid_month"] = d["mid_month_settle"].to_numpy(float)
    b, r = d["bday_of_month"].to_numpy(), d["bdays_to_month_end"].to_numpy()
    f["early_month"] = np.isin(b, (2, 3, 4)).astype(float)       # détente après la fin de mois
    f["late_month"] = np.isin(r, (1, 2, 3, 4)).astype(float)     # tension avant la fin de mois
    for c in ("settle_coupons", "net_coupons", "net_bills", "net_settle"):
        v = np.nan_to_num(d[c].to_numpy(float)) / 100
        f[c], f[f"{c}_lag"] = v, np.r_[0.0, v[:-1]]
    # Retours autorégressifs propres à certains jours (AR périodique) : part du saut de la veille qui s'efface.
    y1 = np.r_[0.0, np.clip(np.nan_to_num(d["y_bp"].to_numpy(float)), -40, 40)[:-1]]
    f["rev_month"] = f["month_start"] * y1
    f["rev_mid"] = np.r_[0.0, f["mid_month"][:-1]] * y1
    f["rev_settle"] = (f["settle_coupons_lag"] > 0) * (1 - f["month_start"]) * y1
    return f


def past_scale(y: np.ndarray, halflife: float, floor: float = 0.5) -> np.ndarray:
    """Échelle : moyenne exponentielle des |y| passés (bornés à 15 pb), décalée d'un jour, donc causale."""
    a = 1 - 0.5 ** (1 / halflife)
    v = np.minimum(np.abs(y), 15.0)
    s = lfilter([a], [1, -(1 - a)], v, zi=[(1 - a) * 1.0])[0]
    return floor + np.r_[1.0, s[:-1]]


def pacf_to_coef(r: np.ndarray) -> np.ndarray:
    """Autocorrélations partielles dans (-1, 1) -> coefficients AR stables (Durbin-Levinson)."""
    c = np.zeros(0)
    for k in r:
        c = np.r_[c - k * c[::-1], k]
    return c


class GARCH11:
    """h(t) = w + a e(t-1)^2 + b h(t-1), innovations de Student standardisées, maximum de vraisemblance."""

    def fit(self, e: np.ndarray) -> "GARCH11":
        self.v0 = float(np.mean(np.minimum(e ** 2, np.quantile(e ** 2, 0.98)))) + 1e-3
        self.clip = 25 * self.v0                  # un choc géant ne doit pas gonfler h pendant des mois

        def nll(q):
            w, a, b, nu = self._unpack(q)
            h = self._h(e, w, a, b)
            z2 = e ** 2 / h
            return -np.mean(gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * np.log(np.pi * (nu - 2))
                            - .5 * np.log(h) - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))

        starts = [np.array([-3.0, -1.5, 2.0, 1.0]), np.array([-1.5, 0.0, 1.0, 1.0])]
        best = min((minimize(nll, s, method="L-BFGS-B", bounds=[(-9, 3), (-6, 6), (-3, 6), (-2.5, 4)]) for s in starts),
                   key=lambda r: r.fun)
        self.w, self.a, self.b, self.nu = self._unpack(best.x)
        self.nll = float(best.fun)
        return self

    def _unpack(self, q):
        persistence = 0.995 / (1 + np.exp(-q[2]))
        share = 1 / (1 + np.exp(-q[1]))
        return self.v0 * np.exp(q[0]), persistence * share, persistence * (1 - share), 2.05 + np.exp(q[3])

    def _h(self, e, w, a, b):
        u = w + a * np.minimum(np.r_[self.v0, e[:-1] ** 2], self.clip)
        return lfilter([1.0], [1, -b], u, zi=[b * self.v0])[0]

    def variance(self, e: np.ndarray) -> np.ndarray:
        """Variance prévue pour chaque date, à partir des erreurs strictement antérieures."""
        return self._h(e, self.w, self.a, self.b)


class ArimaSpec:
    """Moyenne conditionnelle : ARIMA(p, d, q) avec régresseurs, estimé par CSS robuste."""

    def __init__(self, p=0, q=1, d=1, regs=(), scaled=True, halflife=40.0, window=None, decay=None, ridge=10.0,
                 standardize=True, delta=0.25):
        self.p, self.q, self.d = p, q, d
        self.regs = tuple(regs)
        self.scaled = scaled               # effets des régresseurs proportionnels à la volatilité récente
        self.halflife = halflife           # demi-vie (jours) de cette échelle
        self.window = window               # nombre de fixings d'apprentissage, None = tout
        self.decay = decay                 # demi-vie (jours) des poids d'apprentissage
        self.ridge = ridge                 # réduction des effets vers zéro
        self.standardize = standardize     # erreurs divisées par l'échelle : chaque régime pèse autant
        self.delta = delta                 # lissage de la valeur absolue (en unités d'échelle)

    def _design(self, d):
        d = d[COLS]
        y = np.nan_to_num(d["y_bp"].to_numpy(float))
        lag = np.nan_to_num(d["sofr_lag1_iorb"].to_numpy(float))
        s = past_scale(y, self.halflife)
        f = regressors(d)
        W = np.column_stack([f[k] for k in self.regs]) if self.regs else np.zeros((len(y), 0))
        if self.scaled:                    # les termes rev_* sont déjà en pb
            W = W * np.column_stack([np.ones(len(y)) if k.startswith("rev_") else s for k in self.regs]) if self.regs else W
        if self.d == 0:                    # ARMA sur le niveau de x, avec constante
            W = np.column_stack([W, np.ones(len(y))])
        return y, lag, s, W

    def _errors(self, v, W, theta):
        k = W.shape[1]
        b = theta[:k]
        phi, ma = pacf_to_coef(np.tanh(theta[k:k + self.p])), -pacf_to_coef(np.tanh(theta[k + self.p:]))
        u = v - W @ b
        num, den = np.r_[1.0, -phi], np.r_[1.0, ma]
        return lfilter(num, den, u), num, den

    def estimate(self, d):
        y, lag, s, W = self._design(d)
        v = y if self.d == 1 else lag + y
        n, k = len(y), W.shape[1]
        wt = np.ones(n) if self.decay is None else 0.5 ** ((n - 1 - np.arange(n)) / self.decay)
        wt[:25] = 0.0                      # amorçage
        if self.window:
            wt[:max(0, n - self.window)] = 0.0
        if self.standardize:
            wt = wt / s
        wt = wt / wt.sum()
        pen = np.full(k, self.ridge / n)
        if self.d == 0 and k:
            pen[-1] = 0.0

        def loss(th):
            e = self._errors(v, W, th)[0]
            r = e / s
            return float(wt @ (s * (np.sqrt(r ** 2 + self.delta ** 2) - self.delta)) + (pen * th[:k]) @ th[:k])

        def grad(th):
            e, num, den = self._errors(v, W, th)
            r = e / s
            g = wt * r / np.sqrt(r ** 2 + self.delta ** 2)
            out = np.empty(len(th))
            if k:
                out[:k] = -(g @ lfilter(num, den, W, axis=0)) + 2 * pen * th[:k]
            for j in range(k, len(th)):
                t2 = th.copy(); t2[j] += 1e-5
                t1 = th.copy(); t1[j] -= 1e-5
                out[j] = (loss(t2) - loss(t1)) / 2e-5
            return out

        x0 = np.r_[np.zeros(k), np.full(self.p, 0.05), np.full(self.q, 0.1)]
        if self.d == 0:
            x0[k - 1] = np.median(v[-250:])
            x0[k:k + 1] = 1.5
        lim = [(None, None)] * k + [(-2.6, 2.6)] * (self.p + self.q)
        if self.p + self.q + k == 0:
            return np.zeros(0)
        return minimize(loss, x0, jac=grad, method="L-BFGS-B", bounds=lim, options={"maxiter": 300}).x

    def filter(self, d, theta):
        """Prévisions à un pas pour toutes les lignes de d ; la ligne t n'utilise que y jusqu'à t-1."""
        y, lag, s, W = self._design(d)
        v = y if self.d == 1 else lag + y
        e = self._errors(v, W, theta)[0]
        return y - e, s                    # y - prévision de y = x - prévision de x, dans les deux cas

    def coefficients(self, th) -> pd.Series:
        k = len(self.regs) + (self.d == 0)
        names = list(self.regs) + (["constante"] if self.d == 0 else [])
        ar, ma = pacf_to_coef(np.tanh(th[k:k + self.p])), -pacf_to_coef(np.tanh(th[k + self.p:]))
        return pd.Series(np.r_[th[:k], ar, ma], dtype=float,
                         index=names + [f"ar{i + 1}" for i in range(self.p)] + [f"ma{i + 1}" for i in range(self.q)])


class _TS(Method):
    """Une ou plusieurs moyennes ARIMA (moyennées), puis un intervalle à volatilité variable."""
    family = "séries temporelles"
    step = 1                       # état mis à jour chaque jour via `history`
    refit_every = 21
    specs: tuple[ArimaSpec, ...] = ()
    round_pred = True              # le SOFR est publié au pb : on annonce un pb entier
    round_bounds = True            # même raison : bornes au pb entier
    vol = "garch"                  # garch, ewma ou const
    cal_vol = True                 # élargir l'intervalle les jours de tension calendaire
    calib = 250                    # derniers fixings réservés au calibrage de l'intervalle

    def _mean(self, d, thetas):
        """Prévision non arrondie de y pour chaque ligne (information de la veille) et échelle de volatilité."""
        r = [m.filter(d, th) for m, th in zip(self.specs, thetas)]
        return np.mean([x[0] for x in r], axis=0), r[0][1]

    @staticmethod
    def _tense(d):
        return ((d["month_end"] + d["month_start"] + d["mid_month_settle"]) > 0).to_numpy()

    def _sigma(self, e, s, g):
        if self.vol == "garch":
            return np.sqrt(g.variance(e))
        return s if self.vol == "ewma" else np.ones(len(e))

    def fit(self, train):
        # 1) calibrage : paramètres estimés sans les `calib` derniers fixings, erreurs hors échantillon sur ceux-ci
        y, cut = train["y_bp"].fillna(0).to_numpy(float), len(train) - self.calib
        th = [m.estimate(train.iloc[:cut]) for m in self.specs]
        pred, s = self._mean(train, th)
        e = y - pred
        g = GARCH11().fit(e[25:cut]) if self.vol == "garch" else None
        z, tense = (e / self._sigma(e, s, g))[cut:], self._tense(train)[cut:]
        self.m_tense = 1.0
        if self.cal_vol and tense.sum() >= 8:
            qa, qt = np.quantile(np.abs(z[~tense]), .8), np.quantile(np.abs(z[tense]), .8)
            self.m_tense = float(np.clip(qt / max(qa, 1e-6), 1.0, 4.0))
        self.zq = np.quantile(z / np.where(tense, self.m_tense, 1.0), [.1, .9])
        # 2) réestimation sur tout l'historique pour prévoir
        self.thetas = [m.estimate(train) for m in self.specs]
        pred, s = self._mean(train, self.thetas)
        self.garch = GARCH11().fit((y - pred)[25:]) if self.vol == "garch" else None
        return self

    def _block(self, d, start):
        """Lignes start.. de d ; chacune n'utilise que les cibles strictement antérieures (filtre causal)."""
        raw, s = self._mean(d, self.thetas)
        sig = self._sigma(d["y_bp"].fillna(0).to_numpy(float) - raw, s, self.garch)
        sig = sig * np.where(self._tense(d), self.m_tense, 1.0)
        pred = np.round(raw) + 0.0 if self.round_pred else raw
        lo, hi = raw + self.zq[0] * sig, raw + self.zq[1] * sig
        if self.round_bounds:
            lo, hi = np.round(lo), np.round(hi)
        out = pd.DataFrame({"pred_bp": pred, "lo_bp": np.minimum(lo, pred), "hi_bp": np.maximum(hi, pred)}, index=d.index)
        return out.iloc[start:]

    def predict(self, X, history):
        # Prévision à un pas. Pour un bloc plus long, la prévision du jour remplace la cible inconnue.
        h, out = history[COLS], []
        for i in range(len(X)):
            d = pd.concat([h, X[COLS].iloc[i:i + 1]])
            q = self._block(d, len(h))
            out.append(q)
            if i + 1 < len(X):
                d.iloc[-1, d.columns.get_loc("y_bp")] = q["pred_bp"].iloc[0]
                h = d
        return pd.concat(out)


CALENDAR = ("month_end", "quarter_end", "month_start", "quarter_start", "mid_month", "early_month", "late_month")
TREASURY = ("settle_coupons", "settle_coupons_lag", "net_bills", "net_bills_lag")
DIFF = ArimaSpec(p=1, d=1, q=1, regs=CALENDAR + TREASURY)
LEVEL = ArimaSpec(p=2, d=0, q=1, regs=CALENDAR + TREASURY, window=500)


class ArimaxDiff(_TS):
    name, label = "ts_arimax", "ARIMAX (1,1,1) + GARCH"
    description = "ARIMA sur l'écart SOFR-IORB avec calendrier et règlements du Trésor, intervalle GARCH(1,1)."
    specs = (DIFF,)


class ArmaxLevel(_TS):
    name, label = "ts_armax_level", "ARMAX (2,1) en niveau + GARCH"
    description = "ARMA sur le niveau de l'écart SOFR-IORB, retour vers une moyenne estimée sur deux ans, mêmes régresseurs."
    specs = (LEVEL,)


class ArimaxMix(_TS):
    name, label = "ts_arimax_mix", "Moyenne ARIMAX différence et niveau + GARCH"
    description = "Moyenne simple des deux ARIMAX (avec et sans racine unitaire), intervalle GARCH(1,1)."
    specs = (DIFF, LEVEL)


METHODS = [ArimaxDiff, ArmaxLevel, ArimaxMix]
