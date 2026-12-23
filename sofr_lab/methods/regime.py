"""Changements de régime : marché calme (réserves abondantes) ou tendu, une régression robuste par régime.

Deux façons d'apprendre le régime caché s(J), une chaîne de Markov à deux états :
- `hmm` : le régime est lu dans des signaux observés (taille des variations, écart SOFR-IORB, encours ON RRP) ;
- `msr` : régression à changement de régime ; le régime est lu dans les erreurs de prévision elles-mêmes.

Prévision = somme_k P(s(J) = k | information de J-1) * régression_k(J).
Les probabilités viennent du filtre de Hamilton, qui avance dans le temps. Aucun lissage (l'algorithme qui revient en
arrière avec l'information future) n'est utilisé, ni pour prévoir, ni pour estimer.
Chaque régression de régime est tirée vers la régression commune : peu de jours tendus, donc peu d'information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .linear import GROUPS, design, robust_linear
from .var import RobustForecast

CALM, TENSE = 0, 1


def hamilton(logf: np.ndarray, stay: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Filtre de Hamilton à deux états. `logf` : log-densité de l'observation t sous chaque régime (NaN : pas d'observation).

    Renvoie P(tendu en t | passé strict), P(tendu en t | passé et t), les transitions filtrées et la log-vraisemblance.
    """
    a, b = stay                                  # P(calme -> calme), P(tendu -> tendu)
    top = np.nan_to_num(np.fmax(logf[:, 0], logf[:, 1]))
    f = np.nan_to_num(np.exp(logf - top[:, None]), nan=1.0)
    q = (1 - a) / max(2 - a - b, 1e-12)          # probabilité stationnaire du régime tendu
    prior, post, joint, ll = np.empty(len(f)), np.empty(len(f)), np.zeros((2, 2)), 0.0
    for t, (f0, f1) in enumerate(f.tolist()):
        p = (1 - q) * (1 - a) + q * b if t else q
        den = max((1 - p) * f0 + p * f1, 1e-300)
        if t:
            joint[0, 0] += (1 - q) * a * f0 / den
            joint[0, 1] += (1 - q) * (1 - a) * f1 / den
            joint[1, 0] += q * (1 - b) * f0 / den
            joint[1, 1] += q * b * f1 / den
        q = p * f1 / den
        prior[t], post[t] = p, q
        ll += np.log(den)
    return prior, post, joint, float(ll + top.sum())


def hamilton_loglik(logf: np.ndarray, stay: tuple[float, float]) -> float:
    """Même log-vraisemblance que `hamilton`, seule : version courte pour l'optimiseur."""
    a, b = stay
    c, slope = 1 - a, a + b - 1
    q, den = c / max(2 - a - b, 1e-12), []
    q = (q - c) / slope if abs(slope) > 1e-9 else q        # la 1re étape part de la probabilité stationnaire
    for r in np.exp(np.clip(logf[:, 1] - logf[:, 0], -500, 500)).tolist():
        p = c + slope * q
        v = 1 - p + p * r
        den.append(v)
        q = p * r / v
    return float(np.log(den).sum() + logf[:, 0].sum())


class RegimeModel(RobustForecast):
    family = "changement de régime"
    gate = "hmm"                       # hmm, msr, ou none (un seul régime : point de comparaison)
    signals = ("vol", "spread")        # observations du hmm
    groups = tuple(GROUPS)
    kappa = 3.0                        # réduction de chaque régime vers la régression commune (grand : un seul régime)
    calm_zero = False                  # régime calme : prévoir zéro
    gate_window = 0                    # séances utilisées pour estimer le hmm ; 0 : toutes
    n_em = 8

    # --- variables --------------------------------------------------------------------------------------
    def inputs(self, d):
        s = self.scale(d)
        return design(d, s)[[c for g in self.groups for c in GROUPS[g]]], s

    def observations(self, d):
        """Signaux de la ligne J, tous connus avant 16h30 le jour J (les taux sont ceux de J-1)."""
        x = d["sofr_lag1_iorb"]
        o = {"vol": np.log(0.5 + x.diff().abs().clip(upper=15)),
             "vol5": np.log(0.5 + x.diff().abs().clip(upper=15).rolling(5, min_periods=1).mean()),
             "spread": x.clip(-20, 20) / 5,
             "rrp": -np.log1p(d["rrp_bn"].clip(lower=0)) / 2}
        return np.column_stack([o[k].to_numpy(float) for k in self.signals])

    # --- régime lu dans des signaux ---------------------------------------------------------------------
    @staticmethod
    def _density(o, mu, sd):
        """Densité normale par régime, signaux indépendants à régime donné. Les NaN initiaux sont ignorés."""
        return np.column_stack([np.where(np.isnan(o).any(axis=1), np.nan,
                                         (-.5 * ((o - m) / v) ** 2 - np.log(v)).sum(axis=1)) for m, v in zip(mu, sd)])

    def _fit_hmm(self, train):
        o = self.observations(train)
        o = o[-self.gate_window:] if self.gate_window else o
        o, k = o[~np.isnan(o).any(axis=1)], o.shape[1]
        lo, hi, sd = np.quantile(o, .3, axis=0), np.quantile(o, .85, axis=0), o.std(axis=0) + 1e-3

        def unpack(q):
            stay = tuple(0.5 + 0.4995 / (1 + np.exp(-q[4 * k:4 * k + 2])))
            return q[:2 * k].reshape(2, k), np.exp(q[2 * k:4 * k]).reshape(2, k).clip(.05), stay

        def nll(q):
            mu, v, stay = unpack(q)
            return -hamilton_loglik(self._density(o, mu, v), stay) / len(o)

        x0 = np.r_[lo, hi, np.log(.7 * sd), np.log(.7 * sd), 3.0, 3.0]
        lim = [(None, None)] * (2 * k) + [(-3, 3)] * (2 * k) + [(-3, 7)] * 2
        mu, v, stay = unpack(minimize(nll, x0, method="L-BFGS-B", bounds=lim, options={"maxiter": 60}).x)
        if mu[1].sum() < mu[0].sum():            # convention : le régime 1 est le régime tendu
            mu, v, stay = mu[::-1], v[::-1], stay[::-1]
        return {"mu": mu, "sd": v, "stay": stay}

    def _hmm_prob(self, g, d):
        """P(tendu en J). Les signaux de la ligne J datent de J-1 : on filtre, puis on avance d'un jour."""
        post = hamilton(self._density(self.observations(d), g["mu"], g["sd"]), g["stay"])[1]
        return post * g["stay"][1] + (1 - post) * (1 - g["stay"][0])

    # --- régressions par régime -------------------------------------------------------------------------
    def _experts(self, Z, z, w, pen, b0, prob):
        out = []
        for k, pk in enumerate((1 - prob, prob)):
            if self.calm_zero and k == CALM:
                out.append(np.zeros(len(b0)))
                continue
            share = max((w * pk).sum() / w.sum(), 1e-4)      # peu de jours dans ce régime : réduction plus forte
            out.append(b0 + robust_linear(Z, z - Z @ b0, w * pk + 1e-12, self.l2 * self.kappa / share ** .5, 0.0, self.delta, pen))
        return np.array(out)

    @staticmethod
    def _laplace(res, sc):
        return np.column_stack([-np.abs(res[:, k]) / sc[k] - np.log(2 * sc[k]) for k in range(2)])

    def _fit_msr(self, Z, z, w, pen, b0):
        """EM à probabilités filtrées : régressions pondérées, échelles, transitions, puis filtre ; et on recommence."""
        a = np.abs(z - Z @ b0)
        prob = np.clip(pd.Series(a).ewm(halflife=5).mean().rank(pct=True).to_numpy(), .05, .95)
        stay = (.95, .9)
        for _ in range(self.n_em):
            B = self._experts(Z, z, w, pen, b0, prob)
            res = z[:, None] - Z @ B.T
            sc = np.array([max(np.average(np.abs(res[:, k]), weights=w * pk + 1e-12), .05) for k, pk in enumerate((1 - prob, prob))])
            if sc[1] < sc[0]:
                B, sc, res, stay = B[::-1], sc[::-1], res[:, ::-1], stay[::-1]
            _, prob, J, _ = hamilton(self._laplace(res, sc), stay)
            stay = tuple(np.clip([(J[k, k] + 9) / (J[k].sum() + 10) for k in (0, 1)], .5, .999))
        return {"B": B, "sc": sc, "stay": stay}

    def estimate(self, train):
        F, s = self.inputs(train)
        ok = train["y_bp"].notna().to_numpy() & (np.arange(len(train)) >= 20)
        loc = self.location(F[ok])
        Z, sv = self.standardize(F[ok], loc), s[ok].to_numpy()
        z = np.clip(train["y_bp"].to_numpy(float)[ok] / sv, -self.y_clip, self.y_clip)
        w, pen = self.weights(sv), np.r_[0.1, np.ones(F.shape[1])]
        b0 = robust_linear(Z, z, w, self.l2, 0.0, self.delta, pen)
        m = {"loc": loc, "cols": list(F.columns), "b0": b0, "gate": {}}
        if self.gate == "hmm":
            m["gate"] = self._fit_hmm(train)
            m["B"] = self._experts(Z, z, w, pen, b0, self._hmm_prob(m["gate"], train)[ok])
        elif self.gate == "msr":
            m["gate"] = self._fit_msr(Z, z, w, pen, b0)
            m["B"] = m["gate"]["B"]
        else:
            m["B"] = np.array([b0, b0])
        return m

    # --- prévision --------------------------------------------------------------------------------------
    def _parts(self, m, d):
        """Prévision de chaque régime (en pb) et probabilité du régime tendu, ligne par ligne, sans lire la cible."""
        F, s = self.inputs(d)
        sv = s.to_numpy()
        f = self.standardize(F, m["loc"]) @ m["B"].T
        if self.gate == "hmm":
            p = self._hmm_prob(m["gate"], d)
        elif self.gate == "msr":
            # variation réalisée du jour J, lue dans la ligne J+1 : la dernière ligne reste inconnue
            y = d["sofr_lag1_iorb"].diff().shift(-1).to_numpy()
            z = np.clip(y / sv, -self.y_clip, self.y_clip)
            p = hamilton(self._laplace(z[:, None] - f, m["gate"]["sc"]), m["gate"]["stay"])[0]
        else:
            p = np.zeros(len(d))
        return f * sv[:, None], p

    def raw(self, m, d):
        f, p = self._parts(m, d)
        return (1 - p) * f[:, CALM] + p * f[:, TENSE]

    def probabilities(self, d: pd.DataFrame, params=None) -> pd.Series:
        """P(régime tendu en J | information de J), filtrée."""
        return pd.Series(self._parts(params or self.params, d)[1], index=d.index)

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame(self.params["B"][:, 1:].T, index=self.params["cols"], columns=["calme", "tendu"])


class RegimeSwitching(RegimeModel):
    name, label = "regime_msr", "Régression à changement de régime"
    description = ("Deux régressions robustes, marché calme et marché tendu, pondérées par la probabilité filtrée de chaque "
                   "régime (chaîne de Markov, filtre de Hamilton). Arrondi au pb.")
    gate = "msr"


class RegimeSignals(RegimeModel):
    """Régime lu dans la volatilité, l'écart SOFR-IORB et l'encours ON RRP. Sert de second membre à la moyenne."""
    signals = ("vol", "spread", "rrp")


class RegimeMix(RobustForecast):
    name, label = "regime_mix", "Mélange d'experts par régime"
    family = "changement de régime"
    description = ("Moyenne de deux modèles à régimes : régime lu dans les erreurs de prévision, et régime lu dans la "
                   "volatilité, l'écart SOFR-IORB et l'encours ON RRP. Arrondi au pb.")
    members = (RegimeSwitching, RegimeSignals)

    def estimate(self, train):
        return [c().estimate(train) for c in self.members]

    def raw(self, params, d):
        return np.mean([c().raw(p, d) for c, p in zip(self.members, params)], axis=0)


METHODS = [RegimeSwitching, RegimeMix]
