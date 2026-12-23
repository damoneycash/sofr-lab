"""Gradient boosting (LightGBM, XGBoost) sur une cible mise à l'échelle.

Recette commune, choisie sur VALID :
- cible z = y_bp / échelle, où l'échelle est la moyenne mobile exponentielle des |variations| passées, puis z écrêtée ;
- écarts en pb divisés par la même échelle ;
- poids = échelle x ancienneté : l'erreur minimisée est ainsi proche d'une erreur en pb, récente de préférence ;
- moyenne de 3 graines, retour en pb, arrondi au pb (le SOFR est publié au pb) ;
- intervalle à 80 % : quantiles des erreurs normalisées sur la dernière année, prévues par des modèles qui ne l'ont pas vue.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ..evaluation import Method
from ..panel import FEATURE_GROUPS, FEATURES

BASE = [c for c in FEATURES if c not in FEATURE_GROUPS["market"]]
IN_BP = [c for c in BASE if c.startswith(("sofr_chg", "sofr_gap", "tgcr_chg", "bgcr_chg"))] + [
    "sofr_same_dom_effect", "sofr_p75_gap", "sofr_p25_gap", "sofr_p99_gap", "sofr_p1_gap", "sofr_iqr", "sofr_skew",
    "sofr_tgcr", "sofr_bgcr", "after_month_end_reversal", "last_month_end_jump", "tgcr_p99_gap"]
WARMUP, CLIP, HALF_LIFE = 21, 4.0, 500


def scale_of(d: pd.DataFrame) -> pd.Series:
    """Taille typique d'une variation, en pb. sofr_chg1(J) est la variation de J-1 : rien de J n'est utilisé."""
    a = d["sofr_chg1"].abs().clip(upper=30)
    return a.ewm(halflife=20, min_periods=5).mean().bfill() + 0.5


def design(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Matrice des variables et échelle. `d` : lignes consécutives, sans utiliser la cible."""
    s = scale_of(d)
    X = d[BASE].astype(float).copy()
    X[IN_BP] = X[IN_BP].div(s, axis=0)
    chg, lvl = d["sofr_chg1"], d["sofr_lag1_iorb"]
    # Variation de chaque jour passé, relue dans la ligne suivante ; ne sert qu'avec un décalage d'au moins un mois.
    z = chg.shift(-1) / s
    from_end, from_start = d["bdays_to_month_end"], d["bday_of_month"]

    def past_median(key, w, m):
        return z.groupby(key).transform(lambda v: v.shift(1).rolling(w, min_periods=m).median())

    X["x_dom_med3"], X["x_dom_med6"] = past_median(from_end, 3, 2), past_median(from_end, 6, 3)
    X["x_bom_med6"] = past_median(from_start, 6, 3)
    X["x_lvl_lastmonth"] = (lvl - lvl.groupby(from_end).shift(1)) / s
    X["x_gap60"] = (lvl - lvl.rolling(60).median()) / s
    X["x_scale"] = s
    X["x_zero20"] = chg.eq(0).rolling(20).mean()
    cushion = 1 + d["rrp_bn"] / 200          # l'ON RRP abondant amortit les règlements du Trésor
    X["x_net_tight"] = d["net_settle"] / cushion
    X["x_settle_res"] = X["x_net_tight"] / d["reserves_ratio"].clip(lower=0.1)
    return X, s


def _fit_lgb(X, z, w, seed):
    p = dict(objective="l1", learning_rate=0.04, num_leaves=8, max_depth=4, min_data_in_leaf=20, lambda_l2=10.0,
             feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, seed=seed, num_threads=1, verbose=-1)
    return lgb.train(p, lgb.Dataset(X, z, weight=w, params=p), 300).predict


def _fit_xgb(X, z, w, seed):
    p = dict(objective="reg:pseudohubererror", huber_slope=1.0, eta=0.04, max_depth=3, min_child_weight=20, reg_lambda=10.0,
             colsample_bytree=0.5, subsample=0.7, seed=seed, nthread=1, tree_method="hist")
    m = xgb.train(p, xgb.DMatrix(X, z, weight=w), 200)
    return lambda A: m.predict(xgb.DMatrix(A))


class _Boost(Method):
    family = "gradient boosting"
    refit_every = 42
    learners: tuple = ()
    seeds = 3

    def _train(self, X, y, s, seeds):
        """Renvoie une fonction : matrice -> prévision normalisée."""
        z = np.clip(y / s, -CLIP, CLIP)
        w = 0.5 ** (np.arange(len(y))[::-1] / HALF_LIFE) * np.minimum(s, 10)
        w = w / w.mean()
        parts = [[f(X, z, w, k) for k in range(seeds)] for f in self.learners]
        return lambda A: np.mean([np.mean([g(A) for g in gs], axis=0) for gs in parts], axis=0)

    def fit(self, train):
        D, s = design(train)
        X, s, y = D.to_numpy()[WARMUP:], s.to_numpy()[WARMUP:], train["y_bp"].to_numpy(float)[WARMUP:]
        n, res = len(y), []
        # Dernière année en deux blocs, chacun prévu par un modèle arrêté juste avant lui.
        for a, b in ((n - 252, n - 126), (n - 126, n)):
            g = self._train(X[:a], y[:a], s[:a], 1)
            res.append(y[a:b] / s[a:b] - g(X[a:b]))
        self.q_ = np.quantile(np.concatenate(res), [0.1, 0.9])
        self.model_ = self._train(X, y, s, self.seeds)
        self.columns_ = list(D.columns)
        return self

    def predict(self, X, history):
        cols = [c for c in X.columns if c not in ("sofr", "y_bp", "sofr_change_bp")]
        D, s = design(pd.concat([history[cols], X[cols]]))
        s = s.to_numpy()[-len(X):]
        z = self.model_(D.to_numpy()[-len(X):])
        pred = np.round(z * s) + 0.0
        lo, hi = np.round((z + self.q_[0]) * s), np.round((z + self.q_[1]) * s)
        return pd.DataFrame({"pred_bp": pred, "lo_bp": np.minimum(lo, pred), "hi_bp": np.maximum(hi, pred)}, index=X.index)


class BoostLgbmL1(_Boost):
    name, label = "boost_lgbm_l1", "LightGBM, perte absolue"
    description = "Petits arbres LightGBM qui visent la médiane de la variation du SOFR, ramenée à la volatilité récente."
    learners = (_fit_lgb,)


class BoostXgbHuber(_Boost):
    name, label = "boost_xgb_huber", "XGBoost, perte de Huber"
    description = "Petits arbres XGBoost avec une perte peu sensible aux pics, sur une cible ramenée à la volatilité récente."
    learners = (_fit_xgb,)


class BoostMix(_Boost):
    name, label = "boost_mix", "Boosting combiné (LightGBM + XGBoost)"
    description = "Moyenne simple des deux boostings, arrondie au point de base."
    learners = (_fit_lgb, _fit_xgb)


METHODS = [BoostLgbmL1, BoostXgbHuber, BoostMix]
