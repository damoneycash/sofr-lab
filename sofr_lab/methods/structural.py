"""Modèle structurel de liquidité.

Quatre mécanismes économiques, une vingtaine de paramètres bornés, estimés ensemble par perte robuste (scipy) :
1. demande de réserves : l'écart SOFR-IORB « normal » est une fonction convexe et décroissante de la liquidité
   (réserves + part de l'ON RRP), corrigée des mouvements quotidiens du compte du Trésor (TGA) ;
2. événements : fin de mois/trimestre/année, règlements de titres ; leur effet s'ajoute au niveau normal ;
3. rareté : l'effet des événements grandit quand la liquidité approche du seuil de rareté ;
4. retour au calme : l'effet d'hier s'efface, puis l'écart revient vers son niveau normal, plus vite après une hausse.

écart(J) - écart(J-1) = E(J) - rho x E(J-1) - kappa x [écart(J-1) - E(J-1) - normal(J)]
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..evaluation import Method
from .linear import WARMUP, LinearRobust, recent_scale

# nom : (valeur a priori, borne basse, borne haute, écart-type a priori)
PARAMS = {
    # courbe de demande de réserves
    "seuil": (2900.0, 1200.0, 4000.0, 500.0),        # liquidité (Md$ de 2025) sous laquelle les réserves sont rares
    "croissance": (0.06, 0.0, 0.15, 0.03),           # croissance annuelle du seuil (les banques grandissent)
    "largeur": (300.0, 80.0, 1000.0, 200.0),         # douceur du coude
    "pente": (3.0, 0.0, 20.0, 3.0),                  # pb par `largeur` de liquidité manquante
    "part_rrp": (0.3, 0.0, 1.0, 0.3),                # part de l'ON RRP mobilisable
    "plancher": (-8.0, -15.0, 5.0, 4.0),             # écart SOFR-IORB quand la liquidité abonde
    "poids_courbe": (0.2, 0.0, 1.0, 0.2),            # niveau normal = courbe x poids + médiane récente x (1 - poids)
    # événements, en pb quand les réserves sont abondantes
    "fin_mois": (1.0, 0.0, 10.0, 1.0),
    "fin_trimestre": (1.0, 0.0, 15.0, 2.0),
    "fin_annee": (1.0, 0.0, 20.0, 3.0),
    "debut_mois": (0.0, -5.0, 5.0, 1.0),
    "approche": (0.0, 0.0, 3.0, 0.5),                # tension progressive, 2 à 4 séances avant la fin du mois
    "coupons": (1.0, 0.0, 8.0, 1.0),                 # par 100 Md$ réglés
    "bills_nets": (0.3, 0.0, 5.0, 0.5),              # par 100 Md$ d'émissions nettes
    "tga": (0.3, 0.0, 5.0, 0.5),                     # par 100 Md$ de hausse du compte du Trésor
    "demain": (0.2, 0.0, 3.0, 0.3),                  # anticipation des règlements de demain
    "amplif": (1.0, 0.0, 6.0, 1.0),                  # amplification quand les réserves sont rares
    # dynamique
    "rho": (0.8, 0.0, 1.2, 0.3),                     # part de l'effet d'hier effacée aujourd'hui
    "kappa_haut": (0.2, 0.0, 1.0, 0.2),              # retour vers le normal après une hausse
    "kappa_bas": (0.1, 0.0, 1.0, 0.2),               # et après une baisse
    "inertie": (0.0, -0.5, 0.5, 0.2),                # part de la surprise d'hier qui se prolonge aujourd'hui
    "pression": (0.0, 0.0, 1.0, 0.2),                # pression visible la veille dans les quartiles des transactions
    "srf": (0.0, 0.0, 6.0, 0.5),                     # signal de tension : recours à la facilité repo de la Fed
}
NAMES = list(PARAMS)
# Effets testés puis imposés à 0 : aucun gain sur VALID.
UNUSED = {"approche": 0.0, "pression": 0.0, "fin_annee": 0.0, "tga": 0.0, "demain": 0.0}
T0 = pd.Timestamp("2025-01-01")


def softplus(x):
    return np.logaddexp(0.0, x)


def inputs(d: pd.DataFrame, med_window: int = 20) -> dict[str, np.ndarray]:
    """Grandeurs économiques du jour J et de la veille ; rien au-delà de l'information du panel en J."""
    x = d["sofr_lag1_iorb"].clip(-30, 60)
    q = (d["sofr_p25_gap"] + d["sofr_p75_gap"]) / 2
    week = d["reserves_bn"].ne(d["reserves_bn"].shift()).cumsum()
    # Les réserves sont hebdomadaires : on déduit la hausse du TGA et de l'ON RRP depuis leur dernière mise à jour.
    drift = sum(d[c] - d[c].groupby(week).transform("first") for c in ("tga_bn", "rrp_bn"))
    o = {"x": x, "years": pd.Series((d.index - T0).days / 365.25, d.index), "res": d["reserves_bn"] - drift, "rrp": d["rrp_bn"],
         "med": x.rolling(med_window, min_periods=5).median(), "me": d["month_end"], "qe": d["quarter_end"], "ye": d["year_end"],
         "ms": d["month_start"], "app": d["bdays_to_month_end"].between(2, 4), "y1": d["sofr_lag1_iorb"].diff().clip(-15, 15),
         "coup": d["settle_coupons"] / 100, "bill": d["net_bills"].clip(-150, 150) / 100,
         "tga": d["tga_chg1"].clip(-150, 150) / 100, "next": d["net_settle_next1"].clip(-50, 200) / 100,
         "srf": np.log1p(d["srf_bn"]), "pr": (q - q.rolling(20, min_periods=5).median()).clip(-5, 5)}
    o = pd.DataFrame(o).astype(float).ffill().fillna(0.0)
    lag = o[["me", "qe", "ye", "ms", "coup", "bill", "tga", "next", "srf"]].shift(1).fillna(0.0).add_prefix("l_")
    return {k: v.to_numpy() for k, v in o.join(lag).items()}


def components(p: dict, u: dict) -> dict[str, np.ndarray]:
    """Décomposition de la prévision, en pb."""
    liq = u["res"] + p["part_rrp"] * u["rrp"]
    gap = (p["seuil"] * (1 + p["croissance"]) ** u["years"] - liq) / p["largeur"]
    scarcity = 1 / (1 + np.exp(-np.clip(gap, -30, 30)))                    # 0 : abondance, 1 : rareté
    curve = p["plancher"] + p["pente"] * softplus(np.clip(gap, -30, 30))
    amp = 1 + p["amplif"] * scarcity

    def event(k):
        return amp * (p["fin_mois"] * u[k + "me"] + p["fin_trimestre"] * u[k + "qe"] + p["fin_annee"] * u[k + "ye"]
                      + p["debut_mois"] * u[k + "ms"] + p["coupons"] * u[k + "coup"] + p["bills_nets"] * u[k + "bill"]
                      + p["tga"] * u[k + "tga"] + p["demain"] * u[k + "next"]) + p["srf"] * u[k + "srf"]
    today, before = event("") + amp * p["approche"] * u["app"], event("l_")
    normal = p["poids_courbe"] * curve + (1 - p["poids_courbe"]) * u["med"]
    dev = u["x"] - p["rho"] * before - normal
    k = np.where(dev > 0, p["kappa_haut"], p["kappa_bas"])
    return {"evenement": today, "effacement": -p["rho"] * before, "retour": -k * dev + p["inertie"] * u["y1"] + p["pression"] * u["pr"],
            "courbe": curve, "normal": normal, "rarete": scarcity, "amplification": amp}


class StructuralBase(Method):
    family = "structurel"
    refit_every, step = 21, 21
    halflife = 500
    delta = 1.0               # seuil de la perte robuste, en unités d'échelle
    med_window = 20           # séances utilisées pour le niveau habituel récent
    prior = 0.02              # force du rappel vers les valeurs a priori
    scale_halflife = 15
    y_clip = 8.0
    fixed: dict = {}          # paramètres imposés (tests d'ablation)
    rounding = True
    calib = 500

    @staticmethod
    def _raw(theta, u):
        c = components(theta, u)
        return c["evenement"] + c["effacement"] + c["retour"]

    def _estimate(self, u, y, s, start=None):
        free = [k for k in NAMES if k not in self.fixed]
        p0, lo, hi, sd = (np.array([PARAMS[k][j] for k in free]) for j in range(4))
        w = 0.5 ** (np.arange(len(y))[::-1] / self.halflife) * s
        w = w / w.sum()
        yc = np.clip(y, -self.y_clip * s, self.y_clip * s)

        def residuals(q):
            t = dict(zip(free, p0 + q * sd), **self.fixed)
            e = (yc - self._raw(t, u)) / s
            r = np.abs(e)
            rho = np.where(r <= self.delta, r ** 2, 2 * self.delta * r - self.delta ** 2)       # Huber
            return np.r_[np.sqrt(w * rho), np.sqrt(self.prior / len(free)) * q]
        q0 = np.clip(np.zeros(len(free)) if start is None else (np.array([start[k] for k in free]) - p0) / sd,
                     (lo - p0) / sd + 1e-3, (hi - p0) / sd - 1e-3)
        sol = least_squares(residuals, q0, bounds=((lo - p0) / sd, (hi - p0) / sd), x_scale=1.0, max_nfev=60, ftol=1e-6, xtol=1e-5)
        return dict(zip(free, p0 + sol.x * sd), **self.fixed)

    def _post(self, bp):
        return np.round(bp) + 0.0 if self.rounding else bp

    def fit(self, train):
        y = train["y_bp"].to_numpy(float)
        s = recent_scale(train, self.scale_halflife, 0.5).to_numpy()
        ok = np.isfinite(y) & (np.arange(len(y)) >= 20)
        u = {k: v[ok] for k, v in inputs(train, self.med_window).items()}
        y, s = y[ok], s[ok]
        self.theta = self._estimate(u, y, s)
        n = len(y) - self.calib if len(y) - self.calib > 250 else 250
        past = self._estimate({k: v[:n] for k, v in u.items()}, y[:n], s[:n])
        bp = self._post(self._raw(past, {k: v[n:] for k, v in u.items()}))
        res, ev = (y[n:] - bp) / s[n:], LinearRobust._event(train[ok].iloc[n:])
        self.q = {k: np.quantile(res[ev == k] if (ev == k).sum() >= 30 else res, [.1, .9]) for k in (False, True)}
        return self

    def predict(self, X, history):
        d = pd.concat([history.tail(WARMUP), X])
        s = recent_scale(d, self.scale_halflife, 0.5).to_numpy()
        raw, s = self._raw(self.theta, inputs(d, self.med_window))[-len(X):], s[-len(X):]
        bp = self._post(raw)
        q = np.array([self.q[bool(k)] for k in LinearRobust._event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": bp + q[:, 0] * s, "hi_bp": bp + q[:, 1] * s, "raw_bp": raw}, index=X.index)

    def explain(self, d):
        """Décomposition (pb) de la prévision pour les lignes de d (utiliser au moins 60 lignes de contexte)."""
        return pd.DataFrame(components(self.theta, inputs(d, self.med_window)), index=d.index)


class StructuralLiquidity(StructuralBase):
    name, label = "struct_liquidity", "Modèle structurel de liquidité"
    description = ("Courbe de demande de réserves, effets de fin de mois et de règlement amplifiés quand les réserves sont rares, "
                   "retour au calme après un choc. Dix-huit paramètres bornés et interprétables.")
    fixed = UNUSED


METHODS = [StructuralLiquidity]
