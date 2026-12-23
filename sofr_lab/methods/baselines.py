"""Références simples : toute méthode doit les battre pour mériter d'être retenue."""
import numpy as np
import pandas as pd

from ..evaluation import Method


class _Base(Method):
    family = "référence"

    def fit(self, train):
        e = (train["y_bp"] - self._bp(train)).tail(250)
        self.q = e.quantile([.1, .9]).to_numpy()
        return self

    def _bp(self, X):
        raise NotImplementedError

    def predict(self, X, history):
        b = self._bp(X)
        return pd.DataFrame({"pred_bp": b, "lo_bp": b + self.q[0], "hi_bp": b + self.q[1]}, index=X.index)


class Persistence(_Base):
    name, label = "persistence", "Persistance (SOFR J-1)"
    description = "Le SOFR de demain est égal à celui d'hier."

    def _bp(self, X):
        return -X["d_iorb"].astype(float)


class PolicyAnchor(_Base):
    name, label = "policy_anchor", "Persistance ajustée de la Fed"
    description = "SOFR de la veille plus la variation de l'IORB déjà annoncée et effective le jour même."

    def _bp(self, X):
        return pd.Series(0.0, index=X.index)


METHODS = [Persistence, PolicyAnchor]
