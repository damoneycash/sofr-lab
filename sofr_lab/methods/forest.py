"""Forêts aléatoires, ExtraTrees et forêts de quantiles.

Une forêt classe chaque séance à prévoir avec les séances passées qui lui ressemblent (celles qui tombent dans les mêmes
feuilles). Ces voisins pondérés donnent toute la distribution de la variation, pas seulement sa moyenne (Meinshausen, 2006) :
la prévision est leur centre robuste, l'intervalle leurs quantiles 10 % et 90 %, recalés sur des séances non vues.
Écrit avec scikit-learn et numpy uniquement.

- cible z = y_bp / échelle récente, bornée ; variables en pb divisées par la même échelle ;
- poids = échelle x ancienneté, utilisés pour les coupures et pour les quantiles ;
- prévision arrondie au pb, car le SOFR est publié au pb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from ..evaluation import Method
from ..panel import FEATURES

WARMUP = 60


def recent_scale(d: pd.DataFrame, halflife: float = 15, floor: float = 0.5, clip: float = 15.0) -> pd.Series:
    """Taille typique d'une variation récente de l'écart SOFR-IORB, en pb, jusqu'à J-1."""
    a = d["sofr_lag1_iorb"].diff().abs().clip(upper=clip)
    return (floor + a.ewm(halflife=halflife, min_periods=1).mean()).fillna(floor + 1.0)


def design(d: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """Variables. La ligne J n'utilise que le panel daté de J (déjà point-in-time) et les lignes antérieures."""
    x, k, b = d["sofr_lag1_iorb"], d["bdays_to_month_end"], d["bday_of_month"]
    z1 = x.diff() / s.shift(1)                     # surprise de J-1, dans l'échelle connue en J-1
    f = {}
    # Retour à la moyenne
    f["rev_chg1"], f["rev_chg2"], f["rev_chg3"] = x.diff() / s, d["sofr_chg2"] / s, d["sofr_chg3"] / s
    f["rev_ma5"], f["rev_med20"] = d["sofr_gap_ma5"] / s, d["sofr_gap_med20"] / s
    f["rev_med60"] = (x - x.rolling(60, min_periods=20).median()) / s
    f["rev_lastmonth"] = (x - x.groupby(k).shift(1)) / s
    # Distribution de la veille
    for c in ("sofr_p25_gap", "sofr_p75_gap", "sofr_p99_gap", "sofr_tgcr", "sofr_iqr"):
        f[c] = (d[c] - d[c].rolling(20, min_periods=5).median()) / s
    f["effr_chg1"], f["sofr_volume_z"], f["sofr_volume_chg"] = d["effr_chg1"], d["sofr_volume_z"], d["sofr_volume_chg"]
    # Calendrier
    f["bdays_to_month_end"], f["bday_of_month"] = k, b
    for c in ("month_end", "month_start", "quarter_end", "mid_month_settle", "weekday", "days_since_prev", "tax_date"):
        f[c] = d[c]
    f["after_mid"] = d["mid_month_settle"].shift(1)
    # Saisonnalité : variation normalisée médiane des derniers mois au même rang de séance
    rank = k.where(k <= 9, 100 + b)
    past = z1.shift(-1).clip(-6, 6)                # variation du jour lui-même, relue seulement un mois plus tard au moins
    f["season6"] = past.groupby(rank).transform(lambda v: v.shift(1).rolling(6, min_periods=2).mean())
    f["season3"] = past.groupby(rank).transform(lambda v: v.shift(1).rolling(3, min_periods=2).median())
    # Trésor : règlements du jour, de la veille et à venir
    for c in ("settle_coupons", "settle_bills", "net_settle", "net_bills", "net_coupons", "net_settle_5d", "net_settle_next1",
              "net_settle_next5", "tga_chg1", "tga_chg5"):
        f[c] = d[c]
    f["coupons_lag1"], f["net_lag1"] = d["settle_coupons"].shift(1), d["net_settle"].shift(1)
    f["net_chg"] = d["net_settle"] - f["net_lag1"]
    f["net_tight"] = d["net_settle"] / (1 + d["rrp_bn"] / 200)      # l'ON RRP abondant amortit les règlements
    # Fed et régime
    f["rrp_dlog"], f["rrp_chg"], f["rrp_log"] = d["rrp_log"].diff(), d["rrp_chg"], d["rrp_log"]
    f["srf_bn"], f["srf_lag1"], f["srf_chg"] = d["srf_bn"], d["srf_lag1"], d["srf_bn"] - d["srf_lag1"]
    f["tight"], f["scale"] = x.rolling(20, min_periods=5).median(), s
    f["reserves_bn"], f["zero20"] = d["reserves_bn"], x.diff().eq(0).rolling(20, min_periods=5).mean()
    return pd.DataFrame(f, index=d.index).astype(float)


GROUPS = {
    "retour": ["rev_chg1", "rev_chg2", "rev_chg3", "rev_ma5", "rev_med20", "rev_med60", "rev_lastmonth"],
    "distribution": ["sofr_p25_gap", "sofr_p75_gap", "sofr_p99_gap", "sofr_tgcr", "sofr_iqr", "effr_chg1", "sofr_volume_z", "sofr_volume_chg"],
    "calendrier": ["bdays_to_month_end", "bday_of_month", "month_end", "month_start", "quarter_end", "mid_month_settle", "weekday",
                   "days_since_prev", "tax_date", "after_mid", "season6", "season3"],
    "tresor": ["settle_coupons", "settle_bills", "net_settle", "net_bills", "net_coupons", "net_settle_5d", "net_settle_next1",
               "net_settle_next5", "tga_chg1", "tga_chg5", "coupons_lag1", "net_lag1", "net_chg", "net_tight"],
    "fed": ["rrp_dlog", "rrp_chg", "srf_bn", "srf_lag1", "srf_chg"],
    "regime": ["rrp_log", "tight", "scale", "reserves_bn", "zero20"],
}


def leaf_weights(model, A: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Poids de chaque séance d'apprentissage (B) pour chaque séance à prévoir (A) : co-présence dans les feuilles."""
    La, Lb = model.apply(A), model.apply(B)
    W = np.zeros((len(A), len(B)))
    for t in range(La.shape[1]):
        tot = np.bincount(Lb[:, t], weights=w, minlength=max(La[:, t].max(), Lb[:, t].max()) + 1)
        W += (La[:, t, None] == Lb[None, :, t]) / tot[La[:, t], None]
    return W * w / La.shape[1]


def weighted_quantiles(z: np.ndarray, W: np.ndarray, qs) -> np.ndarray:
    """Quantiles pondérés interpolés, une ligne par séance à prévoir."""
    out = []
    for i, w in enumerate(W):
        v = z if z.ndim == 1 else z[i]
        k = np.flatnonzero(w > 0)
        k = k[np.argsort(v[k], kind="stable")]
        c = np.cumsum(w[k])
        out.append(np.interp(qs, (c - w[k] / 2) / c[-1], v[k]))
    return np.array(out)


def local_adjust(z, W, L, l, l2, delta=1.0, n_iter=6):
    """Forêt localement linéaire : corrige les voisins de ce qui les distingue encore de la séance à prévoir.

    Pour chaque séance, régression de Huber pénalisée de z sur L - l, pondérée par la forêt. Renvoie les z corrigés
    (une ligne par séance) et la constante locale, qui est la prévision centrale.
    """
    Z, c, p = np.empty(W.shape), np.empty(len(W)), L.shape[1] + 1
    pen = np.r_[1e-9, np.full(p - 1, l2)]
    for i, w in enumerate(W):
        k = w > 0
        D = np.column_stack([np.ones(k.sum()), L[k] - l[i]])
        u, y, v = w[k] / w[k].sum(), z[k], 1.0
        for _ in range(n_iter):
            G = D * (u * v)[:, None]
            b = np.linalg.solve(G.T @ D + np.diag(pen), G.T @ y)
            v = 1 / np.maximum(np.abs(y - D @ b) / delta, 1.0)
        c[i] = b[0]
        Z[i] = z - (L - l[i]) @ b[1:]
    return Z, c


class ForestQuantile(Method):
    """Base paramétrable ; les variantes retenues ne changent que les attributs de classe."""
    family = "forêt aléatoire"
    refit_every = 21
    step = 21
    groups = tuple(GROUPS)
    extra = False              # True : ExtraTrees (seuils de coupure tirés au hasard)
    trees = 300
    max_depth = 10
    min_leaf = 10
    max_features = 0.33
    halflife = 500             # poids exponentiels, en séances
    weight_pow = 1.0           # 1 : erreur comptée en pb ; 0 : en unités de volatilité
    scale_halflife = 15
    y_clip = 5.0
    center = (0.5,)            # quantiles moyennés pour la prévision ; (0.5,) = médiane
    use_mean = False           # moyenne pondérée au lieu des quantiles
    local = ()                 # variables de la correction linéaire locale ; vide = forêt simple
    local_l2 = 0.1
    local_delta = 1.0
    local_median = False       # True : quantiles centraux des voisins corrigés au lieu de la constante locale
    stretch = 1.0              # multiplicateur de la prévision avant arrondi
    rounding = True
    calib = 504                # séances passées, en deux blocs, pour recaler l'intervalle
    calib_trees = 150
    seed = 0

    def _data(self, d):
        s = recent_scale(d, self.scale_halflife)
        return design(d, s)[self.cols].fillna(0.0).to_numpy(), s.to_numpy()

    def _grow(self, X, z, s, trees):
        w = 0.5 ** (np.arange(len(z))[::-1] / self.halflife) * np.minimum(s, 10) ** self.weight_pow
        w = w / w.mean()
        cls = ExtraTreesRegressor if self.extra else RandomForestRegressor
        m = cls(trees, max_depth=self.max_depth, min_samples_leaf=self.min_leaf, max_features=self.max_features,
                bootstrap=True, max_samples=0.7, n_jobs=1, random_state=self.seed).fit(X, z, sample_weight=w)
        return m, X, z, w

    def _raw(self, g, A):
        """Centre et quantiles 10/90 de la distribution conditionnelle, en unités d'échelle."""
        m, X, z, w = g
        W = leaf_weights(m, A, X, w)
        if self.local:
            j = [self.cols.index(v) for v in self.local]
            sd = np.maximum(X[:, j].std(0), 1e-6)
            L, l = (np.clip((V[:, j] - X[:, j].mean(0)) / sd, -4, 4) for V in (X, A))
            z, centre = local_adjust(z, W, L, l, self.local_l2, self.local_delta)
        q = weighted_quantiles(z, W, (0.1, 0.9) + tuple(self.center))
        if self.local and not self.local_median:
            c = centre
        else:
            c = (W @ z) / W.sum(1) if self.use_mean else q[:, 2:].mean(1)
        c = c * self.stretch
        return c, np.minimum(q[:, 0], c), np.maximum(q[:, 1], c)

    def _post(self, c, lo, hi, s, widen=0.0):
        r = np.round if self.rounding else (lambda v: v)
        p, a, b = r(c * s) + 0.0, r((lo - widen) * s) + 0.0, r((hi + widen) * s) + 0.0
        return p, np.minimum(a, p), np.maximum(b, p)

    def _calibrate(self, X, y, z, s):
        """Élargissement commun, en unités d'échelle, qui minimise le score d'intervalle à 80 % sur des séances passées
        non vues par la forêt. Viser 80 % de couverture exacte dégrade ce score : le SOFR saute de pb en pb, un bon
        intervalle couvre donc un peu plus de 80 % des séances calmes."""
        n, h, parts = len(y), self.calib // 2, []
        if not h or n < 3 * h:
            return 0.0
        for a, b in ((n - 2 * h, n - h), (n - h, n)):
            parts.append(self._raw(self._grow(X[:a], z[:a], s[:a], self.calib_trees), X[a:b]))
        c, lo, hi = (np.concatenate(v) for v in zip(*parts))
        grid, y, s, score = np.arange(-0.5, 1.01, 0.05), y[-2 * h:], s[-2 * h:], []
        for g in grid:
            _, a, b = self._post(c, lo, hi, s, g)
            score.append(np.mean(b - a + 10 * (np.maximum(a - y, 0) + np.maximum(y - b, 0))))
        return float(grid[np.argmin(score)])

    def fit(self, train):
        self.cols = [c for g in self.groups for c in GROUPS[g]]
        X, s = self._data(train)
        y = train["y_bp"].to_numpy(float)
        X, s, y = X[WARMUP:], s[WARMUP:], y[WARMUP:]
        z = np.clip(y / s, -self.y_clip, self.y_clip)
        self.widen = self._calibrate(X, y, z, s)
        self.forest = self._grow(X, z, s, self.trees)
        return self

    def predict(self, X, history):
        cols = [c for c in X.columns if c not in ("sofr", "y_bp", "sofr_change_bp")]
        A, s = self._data(pd.concat([history[cols], X[cols]]))
        A, s = A[-len(X):], s[-len(X):]
        c, lo, hi = self._raw(self.forest, A)
        p, lo, hi = self._post(c, lo, hi, s, self.widen)
        return pd.DataFrame({"pred_bp": p, "lo_bp": lo, "hi_bp": hi, "raw_bp": c * s}, index=X.index)

    def importances(self) -> pd.Series:
        return pd.Series(self.forest[0].feature_importances_, index=self.cols).sort_values(ascending=False)


class ForestLegacy(Method):
    """Ancien modèle maison : RandomForest sur l'écart SOFR - EFFR, prévision = EFFR(J-1) + écart prévu. Point de comparaison."""
    name, label, family = "forest_legacy", "Ancien modèle maison (RandomForest SOFR-EFFR)", "forêt aléatoire"
    description = "Reproduction de l'ancienne formulation : moyenne d'une RandomForest sur l'écart SOFR-EFFR, sans normalisation."
    refit_every = 21
    params = dict(n_estimators=60, max_depth=5, min_samples_leaf=5, max_features=0.8)

    def fit(self, train):
        X = train[FEATURES].astype(float)
        self.med = X.median().fillna(0.0)
        # sofr_effr(J+1) = SOFR(J) - EFFR(J) : cible de l'ancien modèle ; la dernière ligne n'est pas encore connue.
        y = train["sofr_effr"].shift(-1)
        ok = y.notna()
        self.model = RandomForestRegressor(n_jobs=1, random_state=41, **self.params).fit(X[ok].fillna(self.med), y[ok])
        return self

    def predict(self, X, history):
        spread = self.model.predict(X[FEATURES].astype(float).fillna(self.med))
        # EFFR(J-1) + écart, exprimé face à l'ancre : ancre = SOFR(J-1) + variation de l'IORB
        return pd.DataFrame({"pred_bp": spread - X["sofr_effr"].to_numpy() - X["d_iorb"].to_numpy()}, index=X.index)


class ForestQuantileFinal(ForestQuantile):
    name, label = "forest_quantile", "Forêt de quantiles"
    description = ("Séances passées semblables, trouvées par une forêt aléatoire : prévision par leur moyenne pondérée "
                   "(variations bornées), intervalle par leurs quantiles 10 % et 90 % recalés.")
    refit_every, step, calib_trees = 42, 21, 100
    min_leaf, max_depth, use_mean = 5, 20, True


class ForestLocalFinal(ForestQuantile):
    name, label = "forest_local", "Forêt localement linéaire"
    description = ("Forêt de quantiles dont les séances voisines sont corrigées par une petite régression robuste locale "
                   "(retour à la moyenne, calendrier, règlements du Trésor), prévision arrondie au pb.")
    refit_every, step, calib_trees = 42, 21, 100
    trees = 400
    local = ("rev_chg1", "rev_ma5", "rev_med20", "rev_med60", "month_end", "month_start", "mid_month_settle", "after_mid",
             "settle_coupons", "net_settle", "coupons_lag1", "rrp_dlog", "season6", "srf_chg")


# ForestLegacy sert de comparaison dans le notebook 16 ; il n'est pas proposé au site.
METHODS = [ForestLocalFinal, ForestQuantileFinal]
