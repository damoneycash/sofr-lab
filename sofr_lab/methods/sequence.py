"""Momentum et fenêtres glissantes, lus par des réseaux légers en numpy.

Deux façons de donner le passé récent au modèle :
- `basket` = L : fenêtre brute des L dernières séances (J-1 à J-L), une colonne par séance et par mesure ;
- `momentum` : résumés calculés à la main (pente, somme des variations, part de jours en hausse, paniers de 10 jours).
Échelle : toute la fenêtre de J est divisée par la même volatilité, celle connue en J. La forme du mouvement est
donc conservée, et l'unité est celle de la cible. Le reste (perte, poids, arrondi, intervalle) vient de neural.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .linear import LinearRobust
from .neural import NeuralBase

CHANNELS = ("chg", "tgcr", "volume", "p75", "p99", "effr", "month_end", "coupons")


def window_design(d: pd.DataFrame, scale: pd.Series, length: int, channels=CHANNELS) -> pd.DataFrame:
    """Fenêtre brute : colonnes w_<mesure>_<k>, k = 1 pour la séance J-1, k = length pour la plus ancienne."""
    dev = lambda c: d[c] - d[c].rolling(20, min_periods=5).median()
    # Colonnes de taux et de volume : la ligne J du panel contient déjà la valeur de J-1, donc décalage k-1.
    known = {"chg": d["sofr_lag1_iorb"].diff(), "tgcr": dev("sofr_tgcr"), "p75": dev("sofr_p75_gap"),
             "p99": dev("sofr_p99_gap"), "effr": d["effr_chg1"]}
    out = {}
    for c in channels:
        for k in range(length, 0, -1):
            if c in known:
                out[f"w_{c}_{k}"] = known[c].shift(k - 1) / scale
            elif c == "volume":
                out[f"w_{c}_{k}"] = d["sofr_volume_z"].shift(k - 1)
            elif c == "month_end":          # calendrier de la séance passée : décalage k
                out[f"w_{c}_{k}"] = d["month_end"].shift(k).astype(float)
            else:
                out[f"w_{c}_{k}"] = d["settle_coupons"].shift(k) / 100
    return pd.DataFrame(out, index=d.index)


def momentum_design(d: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    """Résumés de tendance de l'écart SOFR-IORB, connus en J (dernière valeur : J-1). Unité : la volatilité récente."""
    x = d["sofr_lag1_iorb"]
    dx = x.diff()
    f = pd.DataFrame(index=d.index)
    t = np.arange(10) - 4.5
    f["mom_slope10"] = sum(t[9 - k] * x.shift(k) for k in range(10)) / (t @ t) * 10 / scale
    f["mom_sum5"], f["mom_sum10"], f["mom_sum20"] = ((x - x.shift(k)) / scale for k in (5, 10, 20))
    f["mom_ewm"] = dx.ewm(halflife=5, min_periods=1).mean() / scale
    f["mom_up10"] = (dx > .5).rolling(10).mean()
    f["mom_down10"] = (dx < -.5).rolling(10).mean()
    f["mom_cross5_20"] = (x.rolling(5).mean() - x.rolling(20).mean()) / scale
    f["mom_cross10_60"] = (x.rolling(10).mean() - x.rolling(60, min_periods=20).mean()) / scale
    # momentum ajusté du risque : somme des variations / (écart-type x racine de 10)
    f["mom_risk10"] = (x - x.shift(10)) / (np.sqrt(10) * dx.rolling(10).std() + .5)
    b = x.rolling(10).mean()                # panier de 10 séances, glissé d'un jour chaque jour
    f["mom_basket1"], f["mom_basket2"] = (b - b.shift(10)) / scale, (b.shift(10) - b.shift(20)) / scale
    v = d["sofr_volume_z"].rolling(10, min_periods=5).mean()
    f["mom_volume"] = v - v.shift(10)
    return f


class PastMixin:
    """Ajoute au tableau de variables la fenêtre brute et/ou les variables de momentum."""
    basket = 0
    channels = CHANNELS
    momentum = False
    mom_cols: tuple = ()          # vide : toutes

    def _raw(self, d):
        F, s = super()._raw(d)
        parts = [F]
        if self.momentum:
            M = momentum_design(d, s)
            parts.append(M[list(self.mom_cols)] if self.mom_cols else M)
        if self.basket:
            parts.append(window_design(d, s, self.basket, self.channels))
        return pd.concat(parts, axis=1), s


class SeqLinear(PastMixin, LinearRobust):
    """Régression de Huber de linear.py, avec le passé en plus."""
    delta, l2, rounding = 1.0, .05, True

    def coefficients(self):
        return pd.Series(self.coef[1:], index=self.med.index)


class SeqNet(PastMixin, NeuralBase):
    """Perceptron de neural.py, avec le passé en plus."""


class SeqMomentum(SeqNet):
    name, label = "seq_momentum", "Linéaire + réseau, avec momentum"
    description = ("Régression de Huber corrigée par un petit perceptron ; aux variables habituelles s'ajoutent des mesures de momentum "
                   "(pente, somme, part de hausses, paniers de 10 jours). Prévision arrondie au pb.")
    momentum, residual = True, True


class SeqWindow10(SeqNet):
    name, label = "seq_window10", "Perceptron sur 10 séances glissantes"
    description = ("Perceptron qui lit la fenêtre brute des 10 dernières séances (variation du SOFR, écart au TGCR, volume) "
                   "et les variables du jour J. Prévision arrondie au pb.")
    basket, channels = 10, ("chg", "tgcr", "volume")
    decay, drop_x, refit_every = 2.0, .3, 126


METHODS = [SeqMomentum, SeqWindow10]
