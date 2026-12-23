"""Réseaux de neurones légers, écrits en numpy (aucune dépendance à torch).

Même cadre que les modèles linéaires : cible divisée par la volatilité récente, bornée, perte de Huber,
poids exponentiels, prévision arrondie au pb. Le réseau remplace ou complète la partie linéaire :
- nn_residual : régression de Huber + petit perceptron qui apprend ce que la partie linéaire a manqué ;
- nn_mlp      : perceptron seul ;
- nn_gru      : réseau récurrent sur les dernières séances, puis perceptron.
Chaque prévision est la moyenne de plusieurs réseaux qui ne diffèrent que par la graine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .linear import GROUPS, WARMUP, LinearRobust, robust_linear

F32 = np.float32
SEQ = ["rev_chg1", "rev_med20", "dist_p25", "dist_p75", "dist_p99", "tgcr_gap", "effr_chg", "volume_z", "month_end",
       "month_start", "coupons", "bills", "net_settle", "tga_chg", "rrp_dlog", "srf_lag"]


def _sig(a):
    return 1 / (1 + np.exp(-a))


class NetEnsemble:
    """`seeds` réseaux entraînés en parallèle (tableaux [graine, ligne, neurone]), gradients écrits à la main.

    Entrée : X [ligne, variable], et Q [ligne, séance, variable] si gru > 0. Une couche cachée tanh.
    Optimiseur : AdamW, montée linéaire du pas puis décroissance en cosinus.
    """

    def __init__(self, n_x, n_q=0, hidden=16, gru=0, seeds=8, seed=0):
        self.rng = np.random.default_rng(seed)
        self.S, self.H, self.G = seeds, hidden, gru
        g = lambda a, b, k=1.0: (self.rng.standard_normal((seeds, a, b)) * k * np.sqrt(2 / (a + b))).astype(F32)
        zero = lambda b: np.zeros((seeds, 1, b), F32)
        self.p = {"W1": g(n_x + gru, hidden), "b1": zero(hidden), "W2": g(hidden, 1, .1), "b2": zero(1)}
        if gru:
            for k in "zrh":
                self.p |= {"U" + k: g(n_q, gru), "V" + k: g(gru, gru), "c" + k: zero(gru)}
            self.p["cz"] -= 1.0       # au départ, le réseau garde plutôt sa mémoire

    def _drop(self, x, rate):
        if not rate:
            return 1.0
        return (self.rng.random(x.shape, dtype=F32) >= rate).astype(F32) / F32(1 - rate)

    def forward(self, X, Q=None, drop=0.0, indrop=0.0):
        p, tape = self.p, []
        x = np.broadcast_to(X, (self.S, *X.shape))
        if self.G:
            h = np.zeros((self.S, len(X), self.G), F32)
            for t in range(Q.shape[1]):
                q = Q[:, t]
                a = _sig(q @ p["Uz"] + h @ p["Vz"] + p["cz"])
                r = _sig(q @ p["Ur"] + h @ p["Vr"] + p["cr"])
                c = np.tanh(q @ p["Uh"] + (r * h) @ p["Vh"] + p["ch"])
                tape.append((q, h, a, r, c))
                h = (1 - a) * h + a * c
            x = np.concatenate([x, h], axis=2)
        mi = self._drop(x, indrop)
        x = x * mi
        u = np.tanh(x @ p["W1"] + p["b1"])
        mh = self._drop(u, drop)
        return (u * mh @ p["W2"] + p["b2"])[:, :, 0], (x, mi, u, mh, tape)

    def backward(self, go, cache):
        """Gradients à partir de go = d(perte)/d(sortie), forme [graine, ligne]."""
        p, (x, mi, u, mh, tape) = self.p, cache
        T = lambda a: a.transpose(0, 2, 1)
        go = go[:, :, None]
        g = {"W2": T(u * mh) @ go, "b2": go.sum(1, keepdims=True)}
        gu = (go @ T(p["W2"])) * mh * (1 - u * u)
        g |= {"W1": T(x) @ gu, "b1": gu.sum(1, keepdims=True)}
        if self.G:
            gh = ((gu @ T(p["W1"])) * mi)[:, :, -self.G:]
            for k in "zrh":
                g |= {n + k: np.zeros_like(p[n + k]) for n in "UVc"}
            for q, h, a, r, c in reversed(tape):
                gc = gh * a * (1 - c * c)
                gz = gh * (c - h) * a * (1 - a)
                back = gc @ T(p["Vh"])
                gr = back * h * r * (1 - r)
                for k, d, m in (("z", gz, h), ("r", gr, h), ("h", gc, r * h)):
                    g["U" + k] += q.T @ d
                    g["V" + k] += T(m) @ d
                    g["c" + k] += d.sum(1, keepdims=True)
                gh = gh * (1 - a) + back * r + gz @ T(p["Vz"]) + gr @ T(p["Vr"])
        return g

    def fit(self, X, y, w, Q=None, steps=200, lr=.01, decay=.5, drop=.5, indrop=0.0, delta=1.0):
        y, w = y.astype(F32), (w / w.sum()).astype(F32)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(a) for k, a in self.p.items()}
        warm = max(1, steps // 10)
        for it in range(1, steps + 1):
            out, cache = self.forward(X, Q, drop, indrop)
            g = self.backward(np.clip(out - y, -delta, delta) / F32(delta) * w, cache)
            a = lr * (it / warm if it <= warm else .5 * (1 + np.cos(np.pi * (it - warm) / (steps - warm))))
            for k in self.p:
                m[k] = .9 * m[k] + .1 * g[k]
                v[k] = .999 * v[k] + .001 * g[k] ** 2
                if k[0] not in "bc":              # pas de pénalité sur les constantes
                    self.p[k] = self.p[k] * F32(1 - a * decay)
                self.p[k] = (self.p[k] - a * (m[k] / (1 - .9 ** it)) / (np.sqrt(v[k] / (1 - .999 ** it)) + 1e-8)).astype(F32)
        return self

    def predict(self, X, Q=None):
        return self.forward(X, Q)[0]


class NeuralBase(LinearRobust):
    """Base paramétrable. Reprend de LinearRobust les variables, l'échelle, l'arrondi et les intervalles."""
    family = "réseau de neurones"
    refit_every = 63
    delta, l2 = 1.0, 0.05
    rounding = True
    residual = False       # True : le réseau corrige une régression de Huber
    hidden, seeds, steps, lr = 16, 16, 200, .01
    decay, drop_h, drop_x = .5, .5, 0.0
    gru, lookback = 0, 20
    seed = 1

    def _seq(self, Z):
        """Fenêtres [ligne, séance, variable] se terminant à chaque ligne ; début complété par des zéros."""
        if not self.gru:
            return None
        A = Z[:, [1 + self.cols.index(c) for c in SEQ]].astype(F32)
        A = np.concatenate([np.zeros((self.lookback - 1, A.shape[1]), F32), A])
        return np.lib.stride_tricks.sliding_window_view(A, self.lookback, axis=0).transpose(0, 2, 1).copy()

    def _learn(self, Z, Q, z, s):
        w = .5 ** (np.arange(len(z))[::-1] / self.halflife) * s ** self.weight_pow
        b = np.zeros(Z.shape[1])
        if self.residual:
            b = robust_linear(Z, z, w, self.l2, 0.0, self.delta, np.r_[.1, np.ones(Z.shape[1] - 1)])
        net = NetEnsemble(Z.shape[1] - 1, len(SEQ), self.hidden, self.gru, self.seeds, self.seed)
        net.fit(Z[:, 1:].astype(F32), z - Z @ b, w, Q, self.steps, self.lr, self.decay, self.drop_h, self.drop_x, self.delta)
        return b, net

    @staticmethod
    def _apply(model, Z, Q):
        """Prévision de chaque graine, en unités de volatilité."""
        b, net = model
        return Z @ b + net.predict(Z[:, 1:].astype(F32), Q)

    def fit(self, train):
        self.cols = [c for g in self.groups for c in GROUPS[g] if c not in self.drop]
        F, s = self._raw(train)
        y = train["y_bp"]
        ok = y.notna().to_numpy() & (np.arange(len(y)) >= 20)
        F, s, y = F[ok], s[ok].to_numpy(), y[ok].to_numpy(float)
        # Normalisation robuste, comme pour les modèles linéaires ; variables rares non centrées.
        self.med, q = F.median().fillna(0.0), F.quantile(.75) - F.quantile(.25)
        rare = q < 1e-9
        sd = F.std().replace(0, 1.0).fillna(1.0)
        iqr = (q / 1.349).where(~rare, 1.0)
        self.iqr = iqr.where(rare | (iqr > .1 * sd), sd)
        Z = self._std(F)
        Q = self._seq(Z)
        z = np.clip(y / s, -self.y_clip, self.y_clip)
        cut = lambda a, sl: None if a is None else a[sl]
        self.model = self._learn(Z, Q, z, s)
        # Intervalle : résidus d'un second modèle ajusté sans les `calib` dernières séances.
        n = len(z) - self.calib
        first = n if n > 250 else 0
        old = self._learn(Z[:n], cut(Q, slice(n)), z[:n], s[:n]) if first else self.model
        raw = self._apply(old, Z[first:], cut(Q, slice(first, None))).mean(0) * s[first:]
        self.oos = pd.DataFrame({"raw": raw, "y": y[first:], "s": s[first:], "event": self._event(train[ok].iloc[first:])},
                                index=F.index[first:])
        self.q = self._quantiles(self.oos, self._post(raw))
        return self

    def predict(self, X, history):
        d = pd.concat([history.tail(WARMUP), X])
        F, s = self._raw(d)
        Z = self._std(F)
        Q = self._seq(Z)
        k = len(X)
        s = s.to_numpy()[-k:]
        each = self._apply(self.model, Z[-k:], None if Q is None else Q[-k:]) * s
        raw = each.mean(0)
        bp = self._post(raw)
        q = np.array([self.q[bool(e)] for e in self._event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": bp + q[:, 0] * s, "hi_bp": bp + q[:, 1] * s, "raw_bp": raw,
                             "seed_sd_bp": each.std(0)}, index=X.index)

    def coefficients(self):
        raise NotImplementedError("un réseau n'a pas de coefficients lisibles")


class NNResidual(NeuralBase):
    name, label = "nn_residual", "Linéaire + réseau résiduel"
    description = ("Régression de Huber corrigée par un petit perceptron (moyenne de plusieurs graines), "
                   "variables normalisées par la volatilité récente, prévision arrondie au pb.")
    residual = True


class NNMlp(NeuralBase):
    name, label = "nn_mlp", "Perceptron (MLP)"
    description = ("Perceptron à une couche cachée, fortement régularisé, moyenne de plusieurs graines, "
                   "prévision arrondie au pb.")


class NNGru(NeuralBase):
    name, label = "nn_gru", "Réseau récurrent (GRU)"
    description = ("Petit GRU qui lit les 20 dernières séances, puis perceptron avec les variables du jour ; "
                   "moyenne de plusieurs graines, prévision arrondie au pb.")
    gru, seeds, steps = 4, 4, 80
    decay, drop_h, drop_x = 2.0, .5, .3
    refit_every = 126


METHODS = [NNResidual, NNMlp, NNGru]
