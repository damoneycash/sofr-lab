"""Modèles déclenchés par l'état du marché.

Un signal observable, connu en J avant 16h30, règle l'usage des prévisions de quelques modèles existants :
- `switch`    : un modèle en marché calme, un autre en marché tendu ; bascule franche, avec hystérésis, ou progressive ;
- `state`     : poids des modèles selon leurs erreurs passées dans un état de volatilité semblable ;
- `amplitude` : même modèle, multiplié par un coefficient propre à chaque tranche de volatilité.

Les réglages du déclencheur (seuil, poids, coefficients) sont appris dans `fit`, sur des prévisions hors échantillon
du passé : les membres sont réentraînés à dates fixes, tous les 63 fixings, et prévoient le bloc suivant.
« Ne jamais déclencher » et « toujours déclencher » font partie des choix possibles.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from ..evaluation import Method
from .boosting import BoostXgbHuber
from .direction import GRID, LINEAR, SPREAD_ALL, DirOrdinal, Direction, K, Ordinal, Scaler, cell_mass
from .ensemble import boost_raw
from .kernel import KernelSVRFinal
from .linear import WARMUP, LinearHuberFinal, LinearRobust, recent_scale, robust_linear

HIDDEN = ["sofr", "y_bp", "sofr_change_bp"]


# --- membres ----------------------------------------------------------------------------------------------
def regime_weight(s, side):
    """Poids centrés sur le marché calme (side = -1) ou tendu (+1), selon la volatilité récente `s`."""
    v = np.log(s)
    return .1 + .9 / (1 + np.exp(-side * (v - np.median(v)) / (.5 * v.std() + 1e-6)))


class LinearCalm(LinearHuberFinal):
    side = -1

    def _solve(self, Z, z, s, n_total):
        w = .5 ** (np.arange(len(z))[::-1] / self.halflife) * s ** self.weight_pow * regime_weight(s, self.side)
        return robust_linear(Z, z, w, self.l2, self.l1, self.delta, np.r_[.1, np.ones(Z.shape[1] - 1)])


class LinearTense(LinearCalm):
    side = 1


class OrdinalCalm(DirOrdinal):
    """Loi ordinale apprise surtout sur les séances calmes."""
    side = -1

    def _train(self, F, s, y):
        sc = Scaler(F)
        i, j = ([F.columns.get_loc(c) for c in cols] for cols in (LINEAR, SPREAD_ALL))
        w = .5 ** (np.arange(len(y))[::-1] / self.halflife) * regime_weight(s, self.side)
        Z = sc(F)
        o = Ordinal(self.l2_loc, self.l2_spread).fit(Z[:, i], Z[:, j], s, np.clip(y, -K, K), w)

        def run(F, s):
            Z = sc(F)
            P = o.pmf(Z[:, i], Z[:, j], s)
            return P, [cell_mass(P, self.m)]
        return run


class OrdinalTense(OrdinalCalm):
    side = 1


class OrdinalFast(DirOrdinal):
    """Loi ordinale plus réactive : mémoire et échelle courtes."""
    halflife, scale_halflife = 200, 6


MEMBERS = {"ord": DirOrdinal, "lin": LinearHuberFinal, "svr": KernelSVRFinal, "xgb": BoostXgbHuber, "fast": OrdinalFast,
           "ord_c": OrdinalCalm, "ord_t": OrdinalTense, "lin_c": LinearCalm, "lin_t": LinearTense}


def member_raw(m, X, history) -> np.ndarray:
    """Prévision en pb avant arrondi. Loi ordinale : médiane interpolée, dont l'arrondi est la médiane publiée."""
    if isinstance(m, Direction):
        P = m.distribution(X, history)
        C = np.cumsum(P / P.sum(1, keepdims=True), axis=1)
        k = np.argmax(C >= .5 - 1e-9, axis=1)
        r = np.arange(len(k))
        below = np.where(k > 0, C[r, np.maximum(k - 1, 0)], 0.0)
        return GRID[k] - .499 + .998 * np.clip((.5 - below) / np.maximum(C[r, k] - below, 1e-12), 0, 1)
    if isinstance(m, BoostXgbHuber):
        return boost_raw(m, X, history)
    return m.predict(X, history)["raw_bp"].to_numpy(float)


class _Store:
    """Petit cache en mémoire, clé = empreinte exacte des données fournies. Ne change aucun résultat, évite des réentraînements."""

    def __init__(self, size):
        self.size, self.data = size, OrderedDict()

    def get(self, key, make):
        if key not in self.data:
            self.data[key] = make()
            while len(self.data) > self.size:
                self.data.popitem(last=False)
        self.data.move_to_end(key)
        return self.data[key]


_FITTED, _BLOCKS = _Store(24), _Store(1500)


def _digest(d):
    return len(d), int(pd.util.hash_pandas_object(d).to_numpy().sum(dtype=np.uint64))


def fitted(name, train, key):
    return _FITTED.get((name, key), lambda: MEMBERS[name]().fit(train))


# --- signaux ----------------------------------------------------------------------------------------------
def signals(d: pd.DataFrame) -> pd.DataFrame:
    """Signaux de la ligne J, tous connus en J avant 16h30. Plus le signal est haut, plus le marché est tendu."""
    a = d["sofr_lag1_iorb"].diff().abs().clip(upper=15)
    f = pd.DataFrame(index=d.index)
    f["vol5"], f["vol20"] = np.log(.3 + a.rolling(5, min_periods=1).mean()), np.log(.3 + a.rolling(20, min_periods=1).mean())
    f["ewma"] = np.log(recent_scale(d, 15))
    f["event"] = LinearRobust._event(d).astype(float)
    f["srf"] = (d["srf_bn"].rolling(5, min_periods=1).max() > 1).astype(float)      # plus de 1 Md$ emprunté en 5 séances
    f["spread"] = d["sofr_lag1_iorb"].rolling(5, min_periods=1).median().clip(-25, 25)
    f["liquidity"] = -(d["reserves_bn"] + d["rrp_bn"]) / 1000
    return f.ffill().fillna(0.0)


def hysteresis(s: np.ndarray, up: float, down: float) -> np.ndarray:
    """S'allume au-dessus de `up`, ne s'éteint que sous `down`."""
    on, out = False, np.empty(len(s))
    for i, v in enumerate(s):
        on = v > up or (on and v > down)
        out[i] = on
    return out


# --- méthode ----------------------------------------------------------------------------------------------
class Trigger(Method):
    """Base paramétrable ; les variantes retenues ne changent que les attributs de classe."""
    family = "déclenchement"
    refit_every, step = 21, 21
    mode = "switch"                   # switch, state, amplitude
    signal = "ewma"
    gate = "hard"                     # hard, hyst, soft
    calm: tuple = ("ord",)            # membres moyennés en marché calme ; () = prévoir 0
    tense: tuple = ("ord",)           # en marché tendu ; en mode amplitude/state : les membres
    calm_factor = 1.0                 # multiplicateur de la prévision calme
    use_trigger = True                # False : même modèle sans déclencheur (comparaison équitable)
    quantiles = (.3, .4, .5, .6, .7, .8, .9)
    memory = 500                      # demi-vie des erreurs passées, en séances
    tranches = 3
    pull = 60.0                       # rappel du coefficient d'amplitude vers la valeur commune, en séances
    bandwidth = .35                   # mode state : largeur du noyau, en log-volatilité
    sharp = 0.0                       # mode state : 0 = meilleur modèle ; > 0 = poids exp(-sharp x perte relative)
    start, block, calib = 420, 63, 1000

    def names(self):
        return tuple(dict.fromkeys(self.calm + self.tense))

    # --- prévisions hors échantillon du passé -----------------------------------------------------------------
    def _past(self, train):
        """Prévisions des membres pour les `calib` dernières séances, chacune par un modèle arrêté avant son bloc."""
        n, out = len(train), []
        first = max(self.start, self.start + self.block * ((n - self.calib - self.start) // self.block))
        for a in range(first, n, self.block):
            past, X = train.iloc[:a], train.iloc[a:a + self.block].copy()
            X[HIDDEN] = np.nan
            key, kx = _digest(past), _digest(X)
            out.append(pd.DataFrame({k: _BLOCKS.get((k, key, kx), lambda: member_raw(fitted(k, past, key), X, past))
                                     for k in self.names()}, index=X.index))
        return pd.concat(out)

    # --- porte --------------------------------------------------------------------------------------------
    def _gate(self, s, th):
        if self.signal in ("event", "srf"):
            return (s > .5).astype(float)
        if th in (-np.inf, np.inf):
            return np.full(len(s), float(th < 0))
        if self.gate == "hyst":
            return hysteresis(s, th, th - .5 * self.sd)
        if self.gate == "soft":
            return 1 / (1 + np.exp(-np.clip((s - th) / (.35 * self.sd), -30, 30)))
        return (s > th).astype(float)

    def _mean(self, R, names):
        return R[list(names)].mean(axis=1).to_numpy(float) if names else np.zeros(len(R))

    def _switch(self, R, g):
        return (1 - g) * self.calm_factor * self._mean(R, self.calm) + g * self._mean(R, self.tense)

    def fit(self, train):
        key = _digest(train)
        self.models = {k: fitted(k, train, key) for k in dict.fromkeys(self.names() + ("ord",))}
        self.th, self.path = np.inf, None
        if self.mode == "switch" and (self.signal in ("event", "srf") or not self.use_trigger):
            return self                   # rien à apprendre : le déclencheur est un fait observé, ou absent
        R = self._past(train)
        S = signals(train)[self.signal].loc[R.index].to_numpy(float)
        y = train["y_bp"].loc[R.index].to_numpy(float)
        ok = np.isfinite(y)
        w = np.where(ok, .5 ** (np.arange(len(y))[::-1] / self.memory), 0.0)
        y = np.where(ok, y, 0.0)
        self.sd = S.std() + 1e-6
        loss = lambda f: float((w * np.abs(np.round(f) - y)).sum() / w.sum())
        if self.mode == "switch":
            grid = [np.inf, -np.inf] + list(np.unique(np.quantile(S, self.quantiles)))
            self.path = pd.Series([loss(self._switch(R, self._gate(S, t))) for t in grid], index=grid)
            self.th = float(self.path.idxmin())
        elif self.mode == "amplitude":
            base = self._mean(R, self.tense)
            A = np.arange(0, 1.76, .05)
            E = np.abs(np.round(A[:, None] * base) - y) * w                 # coefficient x séance
            common = E.sum(1)
            self.edges = np.quantile(S, np.arange(1, self.tranches) / self.tranches) if self.use_trigger else np.array([])
            b = np.searchsorted(self.edges, S)
            # Perte de la tranche + perte commune ramenée à `pull` séances : peu de données, retour au coefficient commun.
            self.amp = np.array([A[np.argmin(E[:, b == k].sum(1) + self.pull * common / w.sum())] for k in range(len(self.edges) + 1)])
            self.centers = np.array([np.median(S[b == k]) for k in range(len(self.amp))])
        elif self.mode == "state":
            self.S, self.w = S, w
            self.L = np.abs(np.round(R[list(self.tense)].to_numpy(float)) - y[:, None])
        return self

    def activation(self, X, history):
        """Degré de déclenchement en J, de 0 (calme) à 1 (tendu). Mode amplitude : le coefficient appliqué."""
        S = signals(pd.concat([history.tail(WARMUP), X]))[self.signal].to_numpy(float)
        if self.mode == "amplitude":
            s = S[-len(X):]
            return np.interp(s, self.centers, self.amp) if self.gate == "soft" and len(self.amp) > 1 else self.amp[np.searchsorted(self.edges, s)]
        if not self.use_trigger:
            return np.zeros(len(X))
        return self._gate(S, self.th)[-len(X):]

    def _state_weights(self, s):
        k = np.exp(-.5 * ((s[:, None] - self.S) / self.bandwidth) ** 2) if self.use_trigger else np.ones((len(s), len(self.S)))
        k = k * self.w + 1e-9 * self.w
        L = k @ self.L / k.sum(1, keepdims=True)
        rel = L / L.min(1, keepdims=True) - 1
        W = np.exp(-self.sharp * rel) if self.sharp else (rel <= 1e-12).astype(float)
        return W / W.sum(1, keepdims=True)

    def predict(self, X, history):
        R = pd.DataFrame({k: member_raw(self.models[k], X, history) for k in self.names()}, index=X.index)
        if self.mode == "state":
            S = signals(pd.concat([history.tail(WARMUP), X]))[self.signal].to_numpy(float)[-len(X):]
            W = self._state_weights(S)
            g, raw = W.max(1), (R[list(self.tense)].to_numpy(float) * W).sum(1)
        else:
            g = self.activation(X, history)
            raw = g * self._mean(R, self.tense) if self.mode == "amplitude" else self._switch(R, g)
        bp = np.round(raw) + 0.0
        o = self.models["ord"].predict(X, history)          # intervalle : quantiles 10 % et 90 % de la loi ordinale
        return pd.DataFrame({"pred_bp": bp, "lo_bp": np.minimum(o["lo_bp"], bp), "hi_bp": np.maximum(o["hi_bp"], bp),
                             "raw_bp": raw, "trigger": g}, index=X.index)


BASE4 = ("ord", "lin", "svr", "xgb")


class TriggerEvent(Trigger):
    name, label = "trig_event", "Déclenchement les jours d'événement"
    description = ("Moyenne de quatre modèles les jours ordinaires. En fin et début de mois et les jours de règlement de coupons, "
                   "un cinquième modèle, à mémoire courte, s'ajoute. Arrondi au pb.")
    signal, calm, tense = "event", BASE4, BASE4 + ("fast",)


class TriggerVol(Trigger):
    name, label = "trig_vol", "Poids selon la volatilité"
    description = ("Quatre modèles, pondérés selon leurs erreurs passées dans un état de volatilité semblable "
                   "(moyenne des variations des 5 dernières séances). Arrondi au pb.")
    mode, signal, calm, tense, sharp = "state", "vol5", (), BASE4, 20.0


METHODS = [TriggerEvent, TriggerVol]
