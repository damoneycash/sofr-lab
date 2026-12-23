"""Combinaison de modèles.

Huit modèles de familles différentes sont entraînés sur le même passé, puis combinés à poids égaux et fixes :
- prévision centrale : moyenne des huit prévisions AVANT arrondi, éventuellement étirée, puis arrondie au pb ;
- intervalle et probabilités : moyenne de trois lois complètes (deux lois ordinales au pb, une forêt), dont on lit
  les quantiles 10 % et 90 %. Chaque loi est apprise ou calibrée sur le passé seulement.

Pourquoi des poids égaux : les erreurs des membres sont corrélées à 0,9 et leurs MAE se tiennent à quelques centièmes de pb.
Les poids appris (glissants, exponentiels, empilement) n'ont pas fait mieux de façon démontrée sur VALID.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from ..evaluation import Method
from .boosting import BoostXgbHuber
from .boosting import design as boost_design
from .direction import GRID, DirMix, DirOrdinal, K
from .forest import ForestLocalFinal, leaf_weights, local_adjust
from .kernel import KernelSVRFinal
from .linear import LinearBlendFinal
from .neural import NNResidual
from .regime import RegimeMix
from .structural import StructuralLiquidity

HIDDEN = ("sofr", "y_bp", "sofr_change_bp")
CENTER = (DirOrdinal, KernelSVRFinal, BoostXgbHuber, ForestLocalFinal, LinearBlendFinal, StructuralLiquidity, RegimeMix, NNResidual)
LAWS = (DirOrdinal, DirMix, ForestLocalFinal)


def ordinal_law(m, X, history):
    P = m.distribution(X, history)
    return P / P.sum(1, keepdims=True)


def forest_law(m, X, history):
    """Loi au pb : séances voisines, corrigées par la régression locale, pondérées par la forêt."""
    cols = [c for c in X.columns if c not in HIDDEN]
    A, s = m._data(pd.concat([history[cols], X[cols]]))
    A, s = A[-len(X):], s[-len(X):]
    model, B, z, w = m.forest
    W = leaf_weights(model, A, B, w)
    j = [m.cols.index(v) for v in m.local]
    sd = np.maximum(B[:, j].std(0), 1e-6)
    L, l = (np.clip((V[:, j] - B[:, j].mean(0)) / sd, -4, 4) for V in (B, A))
    Z, _ = local_adjust(z, W, L, l, m.local_l2, m.local_delta)
    k = np.clip(np.round(Z * s[:, None]), -K, K).astype(int) + K
    P = np.array([np.bincount(a, weights=b, minlength=len(GRID)) for a, b in zip(k, W)])
    return P / P.sum(1, keepdims=True)


def boost_raw(m, X, history):
    cols = [c for c in X.columns if c not in HIDDEN]
    D, s = boost_design(pd.concat([history[cols], X[cols]]))
    return m.model_(D.to_numpy()[-len(X):]) * s.to_numpy()[-len(X):]


class EnsembleMean(Method):
    name, label = "ens_mean", "Combinaison de huit modèles"
    family = "combinaison"
    description = ("Moyenne à poids égaux de huit modèles de familles différentes, arrondie au pb. Intervalle : moyenne de "
                   "trois lois de probabilité (deux ordinales, une forêt).")
    refit_every, step = 42, 21
    stretch = 1.0            # multiplicateur de la moyenne avant arrondi
    # Membres déjà entraînés, partagés entre variantes : clé = empreinte exacte du passé fourni.
    _cache: OrderedDict = OrderedDict()
    cache_size = 1

    def fit(self, train):
        key = (len(train), int(pd.util.hash_pandas_object(train).sum()))
        if key not in self._cache:
            self._cache[key] = {c.name: c().fit(train) for c in dict.fromkeys(CENTER + LAWS)}
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        self.members = self._cache[key]
        return self

    def member_forecasts(self, X, history) -> tuple[pd.DataFrame, np.ndarray]:
        """Prévisions non arrondies des huit membres (pb) et loi moyenne sur GRID."""
        M, laws, raw = self.members, {}, {}
        for c in LAWS:
            laws[c.name] = (forest_law if c is ForestLocalFinal else ordinal_law)(M[c.name], X, history)
        for c in CENTER:
            if c is DirOrdinal:
                raw[c.name] = laws[c.name] @ GRID
            elif c is BoostXgbHuber:
                raw[c.name] = boost_raw(M[c.name], X, history)
            else:
                raw[c.name] = M[c.name].predict(X, history)["raw_bp"].to_numpy()
        return pd.DataFrame(raw, index=X.index), np.mean(list(laws.values()), axis=0)

    def predict(self, X, history):
        R, P = self.member_forecasts(X, history)
        raw = self.stretch * R.mean(axis=1).to_numpy()
        pred = np.round(raw) + 0.0
        C = np.cumsum(P, axis=1)
        lo, hi = (GRID[np.argmax(C >= a - 1e-9, axis=1)].astype(float) for a in (.1, .9))
        move = np.round(X["d_iorb"].fillna(0).to_numpy(float))[:, None] + GRID      # variation par rapport à la veille
        return pd.DataFrame({"pred_bp": pred, "lo_bp": np.minimum(lo, pred), "hi_bp": np.maximum(hi, pred), "raw_bp": raw,
                             "p_down": (P * (move < 0)).sum(1), "p_stable": (P * (move == 0)).sum(1),
                             "p_up": (P * (move > 0)).sum(1)}, index=X.index)


class EnsembleStretch(EnsembleMean):
    name, label = "ens_stretch", "Combinaison de huit modèles, étirée"
    description = ("Même combinaison, multipliée par 1,1 avant l'arrondi : les membres, robustes, sont prudents et leur moyenne "
                   "l'est encore plus. Même intervalle.")
    stretch = 1.1


METHODS = [EnsembleMean, EnsembleStretch]
