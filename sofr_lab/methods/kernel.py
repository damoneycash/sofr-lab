"""Noyaux et jours analogues.

Même idée de départ que les modèles linéaires : écart à l'ancre = échelle récente x fonction des variables du jour.
Ici la fonction n'est pas une droite : elle s'appuie sur la RESSEMBLANCE entre la journée à prévoir et les journées passées.
- noyau : régression à noyau (linéaire + gaussien) avec perte de Huber, ou SVR, ou processus gaussien ;
- jours analogues : médiane ou moyenne robuste des surprises observées lors des journées les plus semblables.
La ressemblance pondère chaque variable par son importance dans une régression robuste ajustée sur le même passé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from ..evaluation import Method
from .linear import GROUPS, WARMUP, LinearRobust, design, recent_scale, robust_linear

COLS = [c for g in GROUPS.values() for c in g]


def sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0.0)


def weighted_huber_mean(z: np.ndarray, w: np.ndarray, delta: float, n_iter: int = 15) -> float:
    """Moyenne robuste : proche de la médiane si delta est petit, de la moyenne si delta est grand."""
    m = float(np.average(np.clip(z, -delta, delta), weights=w))
    for _ in range(n_iter):
        v = w / np.maximum(np.abs(z - m), delta)
        m = float((v * z).sum() / v.sum())
    return m


class Similarity(Method):
    """Base commune : variables normalisées, distance pondérée, intervalle calibré sur le passé."""
    family = "noyaux et analogues"
    refit_every, step = 21, 21
    halflife = 500            # mémoire, en séances
    window = 1500             # nombre maximal de journées passées comparées
    scale_halflife = 15
    metric_pow = 1.0          # importance -> poids dans la distance ; 0 : toutes les variables à égalité
    metric_l2 = 0.05
    delta = 1.0               # seuil de Huber, en unités d'échelle
    y_clip, x_clip = 8.0, 4.0
    rounding = True
    calib = 500

    def _raw(self, d):
        s = recent_scale(d, self.scale_halflife, 0.5)
        return design(d, s)[COLS], s

    def _z(self, F):
        return ((F - self.med) / self.iqr).clip(-self.x_clip, self.x_clip).fillna(0.0).to_numpy(float)

    def _post(self, bp):
        return np.round(bp) + 0.0 if self.rounding else bp

    def _learn(self, Z, z, s):
        """Apprentissage sur (Z, z) ; renvoie une fonction Z_nouveau -> prévision en unités d'échelle."""
        w = 0.5 ** (np.arange(len(z))[::-1] / self.halflife) * s        # récence x pb
        w = w / w.sum()
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        b = robust_linear(Z1, z, w, self.metric_l2, 0.0, self.delta, np.r_[.1, np.ones(Z.shape[1])])
        m = np.abs(b[1:]) ** self.metric_pow
        m = m / np.sqrt((m ** 2).sum())
        return self._model(Z, z, w, m, b)

    def _model(self, Z, z, w, m, b):
        raise NotImplementedError

    def fit(self, train):
        F, s = self._raw(train)
        y = train["y_bp"]
        pos = np.arange(len(y))
        ok = y.notna().to_numpy() & (pos >= 20) & (pos >= len(y) - self.window)
        F, s, y = F[ok], s[ok].to_numpy(), y[ok].to_numpy(float)
        self.med, q = F.median(), F.quantile(.75) - F.quantile(.25)
        rare, sd = q < 1e-9, F.std().replace(0, 1.0).fillna(1.0)
        self.iqr = (q / 1.349).where(~rare, 1.0)
        self.iqr = self.iqr.where(rare | (self.iqr > .1 * sd), sd)
        self.med = self.med.fillna(0.0)
        Z, z = self._z(F), np.clip(y / s, -self.y_clip, self.y_clip)
        self.dates, self.y, self.s = F.index, y, s
        # Intervalle : le modèle est réajusté sans les `calib` dernières séances, puis jugé sur elles.
        n = len(z) - self.calib if len(z) - self.calib > 250 else 250
        bp = self._post(self._learn(Z[:n], z[:n], s[:n])(Z[n:]) * s[n:])
        res, ev = (y[n:] - bp) / s[n:], LinearRobust._event(train[ok].iloc[n:])
        self.q = {k: np.quantile(res[ev == k] if (ev == k).sum() >= 30 else res, [.1, .9]) for k in (False, True)}
        self.f = self._learn(Z, z, s)          # modèle final : tout le passé disponible
        return self

    def predict(self, X, history):
        F, s = self._raw(pd.concat([history.tail(WARMUP), X]))
        s = s.loc[X.index].to_numpy()
        raw = self.f(self._z(F.loc[X.index])) * s
        bp = self._post(raw)
        q = np.array([self.q[bool(k)] for k in LinearRobust._event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": bp + q[:, 0] * s, "hi_bp": bp + q[:, 1] * s, "raw_bp": raw}, index=X.index)


class KernelHuber(Similarity):
    """Noyau linéaire + gaussien, perte de Huber, résolu par moindres carrés repondérés."""
    l2 = 0.05                 # pénalité de la partie linéaire (0 : pas de partie linéaire)
    amp = 0.5                 # amplitude de la partie gaussienne
    length = 1.0              # portée, en multiples de la distance médiane

    def _kernel(self, A, B, Am, Bm):
        K = self.amp / 0.05 * np.exp(-sqdist(Am, Bm) / (2 * self.ell2)) + 10.0
        return K + A @ B.T / self.l2 if self.l2 else K

    def _model(self, Z, z, w, m, b):
        Zm = Z * m
        D = sqdist(Zm[::3], Zm[::3])
        self.ell2 = self.length ** 2 * np.median(D[D > 0])
        ell2 = self.ell2
        K = self._kernel(Z, Z, Zm, Zm)
        f = np.zeros(len(z))
        for _ in range(12):
            v = w / np.maximum(np.abs(z - f), self.delta)
            a = cho_solve(cho_factor(K + np.diag(1 / v), lower=True, check_finite=False), z, check_finite=False)
            new = K @ a
            done, f = np.abs(new - f).max() < 5e-3, new
            if done:
                break

        def predict(Q):
            self.ell2 = ell2
            return self._kernel(Q, Z, Q * m, Zm) @ a
        return predict


class KernelSVR(Similarity):
    """Régression à vecteurs de support, noyau gaussien."""
    C, eps, length = 1.0, 0.3, 1.0

    def _model(self, Z, z, w, m, b):
        from sklearn.svm import SVR
        Zm = Z * m
        D = sqdist(Zm[::3], Zm[::3])
        g = 1 / (2 * self.length ** 2 * np.median(D[D > 0]))
        svr = SVR(C=self.C, epsilon=self.eps, gamma=g, cache_size=100).fit(Zm, z, sample_weight=w * len(w))
        return lambda Q: svr.predict(Q * m)


class KernelGP(Similarity):
    """Processus gaussien ; portée et amplitudes choisies par vraisemblance, bruit plus fort sur les jours anciens."""
    window = 800

    def _model(self, Z, z, w, m, b):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct
        Zm = Z * m
        D = sqdist(Zm[::3], Zm[::3])
        k = ConstantKernel(.5, (1e-2, 10)) * RBF(np.sqrt(np.median(D[D > 0])), (.05, 50)) + ConstantKernel(.5, (1e-2, 20)) * DotProduct(1)
        noise = np.var(z) * np.clip(np.mean(w) / w, .1, 20)
        gp = GaussianProcessRegressor(k, alpha=noise, normalize_y=False).fit(Zm, np.clip(z, -3, 3))
        return lambda Q: gp.predict(Q * m)


class AnalogDays(Similarity):
    """k journées les plus proches ; surprise robuste, corrigée des différences restantes si `adjust` > 0."""
    k = 60
    adjust = 0.0              # 0 : moyenne pure des analogues ; 1 : corrigée par la pente globale robuste

    def _model(self, Z, z, w, m, b):
        Zm, lin = Z * m, b[0] + Z @ b[1:]
        k = min(self.k, len(z) - 1)

        def neighbours(Q):
            D = sqdist(Q * m, Zm)
            h2 = np.partition(D, k, axis=1)[:, k:k + 1] + 1e-9
            return np.maximum(1 - D / h2, 0.0) * w          # poids d'Epanechnikov x récence

        def predict(Q):
            W, lq = neighbours(Q), b[0] + Q @ b[1:]
            return np.array([weighted_huber_mean((z + self.adjust * (l - lin))[r > 0], r[r > 0], self.delta)
                             for r, l in zip(W, lq)])
        self.neighbours = neighbours
        return predict

    def analogues(self, X, history, n=10):
        """Les n journées passées les plus semblables à la première ligne de X (pour l'explication)."""
        F, s = self._raw(pd.concat([history.tail(WARMUP), X]))
        r = self.neighbours(self._z(F.loc[X.index[:1]]))[0]
        o = pd.DataFrame({"poids_%": 100 * r / r.sum(), "ecart_bp": self.y, "echelle": self.s}, index=self.dates)
        return o.sort_values("poids_%", ascending=False).head(n)


class KernelSVRFinal(KernelSVR):
    name, label = "kernel_svr", "SVR à noyau gaussien"
    description = ("Régression à vecteurs de support : la prévision s'appuie sur les journées passées qui ressemblent à celle du jour. "
                   "Variables normalisées par la volatilité récente, prévision arrondie au pb.")
    C, eps = 3.0, 0.15


class AnalogDaysFinal(AnalogDays):
    name, label = "analog_days", "Jours analogues"
    description = ("Moyenne robuste des surprises des 60 journées passées les plus semblables (place dans le mois, règlements, "
                   "régime, mouvement récent), corrigée des différences restantes et arrondie au pb.")
    k, adjust, delta = 60, 1.0, 0.5


METHODS = [KernelSVRFinal, AnalogDaysFinal]
