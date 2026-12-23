"""Direction et distribution au point de base près.

Le SOFR est publié au pb : on prévoit une probabilité pour chaque variation entière, de -K à +K pb autour de l'ancre.

- Loi ordinale : une loi de Student (3 degrés de liberté) découpée au pb, dont le centre et la largeur dépendent des
  variables, plus une masse supplémentaire sur « aucun mouvement ». Maximum de vraisemblance pénalisé, en numpy.
- Sens (baisse / stable / hausse) : la même loi et, au choix, une régression logistique multinomiale (`logit`), un modèle
  à deux étages « bouge ? » puis « dans quel sens ? » (`hurdle`) ou de petits arbres LightGBM (`trees`).
- Assemblage : le classifieur donne le sens, la loi ordinale donne l'amplitude sachant le sens.
- Calibration : température et biais par classe, estimés sur les deux dernières années du passé, prévues par des
  modèles qui ne les avaient pas vues.

La prévision est la médiane de la loi, l'intervalle ses quantiles 10 % et 90 %. p_down, p_stable et p_up se rapportent
au SOFR de la veille : les jours où l'IORB bouge, la loi (écart à l'ancre) est décalée d'autant.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from ..evaluation import Method
from .linear import GROUPS, WARMUP, design, recent_scale

K = 60                                   # variations possibles : -60 ... +60 pb (extrêmes regroupés)
GRID = np.arange(-K, K + 1)
LINEAR = [c for g in GROUPS.values() for c in g]
RAW = ["sofr_iqr", "sofr_skew", "sofr_p1_gap", "bgcr_volume_share", "sofr_volume_chg", "tgcr_iorb", "effr_iorb", "obfr_effr",
       "sofr_lag1_iorb", "sofr_same_dom_effect", "rrp_bn", "rrp_chg5", "reserves_ratio", "tga_chg5", "bdays_to_month_end",
       "bday_of_month", "weekday", "days_to_next", "mature_total", "net_settle_5d", "last_month_end_jump"]


def spread_vars(d: pd.DataFrame, F: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """Variables qui annoncent un mouvement, quel que soit son sens. Mêmes règles : rien de J qui ne soit connu à 16h30."""
    c = d["sofr_lag1_iorb"].diff()
    g = pd.DataFrame(index=d.index)
    g["log_scale"] = np.log(s)
    g["log_fast"] = np.log(0.3 + c.abs().clip(upper=15).ewm(halflife=4, min_periods=1).mean())
    g["zeros10"], g["zeros40"] = (c.eq(0).rolling(w, min_periods=5).mean() for w in (10, 40))
    g["abs_chg1"] = F["rev_chg1"].abs().clip(upper=5)
    g["abs_med20"] = F["rev_med20"].abs().clip(upper=5)
    g["abs_seasonal"] = F["seasonal"].abs()
    g["log_iqr"] = np.log1p(d["sofr_iqr"].clip(lower=0))
    g["abs_net"] = d["net_settle"].abs() / 100
    g["abs_rrp_chg"] = np.log1p(d["rrp_chg"].abs())
    return g


SPREAD = ["log_scale", "log_fast", "zeros10", "zeros40", "abs_chg1", "abs_med20", "abs_seasonal", "log_iqr", "abs_net", "abs_rrp_chg"]
SPREAD_ALL = SPREAD + ["month_end", "quarter_end", "month_start", "quarter_start", "mid_month_settle", "month_end_m1",
                       "month_end_m2_4", "month_day2_3", "after_mid", "coupons", "bills", "tight", "low_rrp", "reserves", "srf", "monday"]


def features(d: pd.DataFrame, halflife: float) -> tuple[pd.DataFrame, pd.Series]:
    s = recent_scale(d, halflife)
    F = design(d, s)[LINEAR]
    return pd.concat([F, spread_vars(d, F, s), d[RAW].astype(float)], axis=1), s


class Scaler:
    """Centrage et réduction robustes, appris sur l'entraînement ; indicatrices laissées telles quelles."""

    def __init__(self, F: pd.DataFrame, clip: float = 4.0):
        q = F.quantile(.75) - F.quantile(.25)
        sd = F.std().replace(0, 1.0).fillna(1.0)
        rare = q < 1e-9
        self.scale = (q / 1.349).where(~rare, 1.0)
        self.scale = self.scale.where(rare | (self.scale > .1 * sd), sd)
        self.med, self.clip = F.median().fillna(0.0), clip

    def __call__(self, F):
        return ((F - self.med) / self.scale).clip(-self.clip, self.clip).fillna(0.0).to_numpy(float)


# --- loi ordinale -----------------------------------------------------------------------------------------
def _cdf(t):
    u = t / np.sqrt(3)
    return .5 + (u / (1 + u * u) + np.arctan(u)) / np.pi


def _pdf(t):
    return 2 / (np.pi * np.sqrt(3)) / (1 + t * t / 3) ** 2


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Ordinal:
    """P(y = k) = pi 1[k=0] + (1 - pi) [G((k+½-mu)/sigma) - G((k-½-mu)/sigma)], mu = s·Zb, sigma = exp(Vg), pi = logit⁻¹(Vh)."""

    def __init__(self, l2_loc, l2_spread, inflate=True):
        self.l2_loc, self.l2_spread, self.inflate = l2_loc, l2_spread, inflate

    def fit(self, Z, V, s, y, w):
        Z, V = np.c_[np.ones(len(Z)), Z], np.c_[np.ones(len(V)), V]
        a, c, w = Z.shape[1], V.shape[1], w / w.sum()
        ZS, zero = Z * s[:, None], y == 0
        pen = np.r_[.1 * self.l2_loc, np.full(a - 1, self.l2_loc), 1e-4, np.full(c - 1, self.l2_spread),
                    1e-3, np.full(c - 1, self.l2_spread)]
        x0 = np.zeros(a + 2 * c)
        x0[a] = np.log(max(np.average(np.abs(y), weights=w) * .6, .2))
        x0[a + c] = -2.0

        def f(x):
            mu, sg = ZS @ x[:a], np.exp(np.clip(V @ x[a:a + c], -4, 5))
            pi = _sig(V @ x[a + c:]) if self.inflate else np.zeros(len(y))
            u, l = (y + .5 - mu) / sg, (y - .5 - mu) / sg
            q = _cdf(u) - _cdf(l)
            p = np.maximum(pi * zero + (1 - pi) * q, 1e-12)
            gu, gl, r = _pdf(u), _pdf(l), w / p
            dmu, dsg = r * (1 - pi) * (gl - gu) / sg, r * (1 - pi) * (gl * l - gu * u)
            dpi = r * (zero - q) * pi * (1 - pi)
            g = -np.r_[ZS.T @ dmu, V.T @ dsg, V.T @ dpi if self.inflate else np.zeros(c)] + pen * x
            return -(w @ np.log(p)) + .5 * pen @ (x * x), g

        self.x = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 250, "maxfun": 300}).x
        self.a, self.c = a, c
        return self

    def pmf(self, Z, V, s):
        Z, V, x, a, c = np.c_[np.ones(len(Z)), Z], np.c_[np.ones(len(V)), V], self.x, self.a, self.c
        mu, sg = (Z @ x[:a]) * s, np.exp(np.clip(V @ x[a:a + c], -4, 5))
        pi = _sig(V @ x[a + c:]) if self.inflate else np.zeros(len(mu))
        edges = _cdf((GRID[:-1] + .5 - mu[:, None]) / sg[:, None])
        P = np.diff(np.c_[np.zeros(len(mu)), edges, np.ones(len(mu))], axis=1) * (1 - pi)[:, None]
        P[:, K] += pi
        return np.maximum(P, 1e-15)


def cell_mass(P, m):
    """Regroupe la loi en 2m+1 cases : <= -m, ..., -1, 0, 1, ..., >= m."""
    c = np.clip(GRID, -m, m) + m
    return np.stack([P[:, c == j].sum(1) for j in range(2 * m + 1)], axis=1)


def recalibrate(L, theta):
    """L : log-probabilités par case ; theta = (température, biais des baisses, biais des hausses)."""
    m = L.shape[1] // 2
    e = theta[0] * L + np.r_[np.full(m, theta[1]), 0.0, np.full(m, theta[2])]
    e = np.exp(e - e.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# --- méthode ----------------------------------------------------------------------------------------------
class Direction(Method):
    """Base paramétrable ; les variantes retenues ne changent que les attributs de classe."""
    family = "direction"
    refit_every = 21
    step = 21
    parts: tuple = ("ordinal",)          # classifieurs de sens, combinés par moyenne des log-probabilités
    calibrated = True
    calib, folds = 504, 2                # séances passées utilisées pour calibrer, en blocs successifs
    calib_bias = True                    # False : température seule
    calib_pen = 0.02                     # rappel vers « pas de correction »
    halflife = 500                       # poids exponentiels, en séances
    scale_halflife = 15
    l2_loc, l2_spread, inflate = 0.02, 0.02, True
    memories: tuple = ()                 # plusieurs demi-vies pour la loi ordinale (lois moyennées) ; vide = halflife
    m = 1                                # cases des classifieurs : 1 = baisse/stable/hausse, 3 = <=-3, -2, ..., >=3
    C = 0.02                             # régression logistique : inverse de la pénalité, par observation moyenne
    trees, leaves, seeds = 150, 6, 2

    def _train(self, F, s, y):
        """Apprend tous les étages ; renvoie une fonction (F, s) -> (loi ordinale, liste des probabilités de sens)."""
        n, cls = len(y), np.clip(y, -self.m, self.m).astype(int) + self.m
        w = .5 ** (np.arange(n)[::-1] / self.halflife)
        w = w / w.mean()
        sc = Scaler(F)
        i_loc = [F.columns.get_loc(c) for c in LINEAR]
        i_sp = [F.columns.get_loc(c) for c in SPREAD_ALL]
        i_log = i_loc + [F.columns.get_loc(c) for c in SPREAD]
        Z = sc(F)
        ods = [Ordinal(self.l2_loc, self.l2_spread, self.inflate).fit(
            Z[:, i_loc], Z[:, i_sp], s, np.clip(y, -K, K), .5 ** (np.arange(n)[::-1] / h)) for h in self.memories or (self.halflife,)]
        lr = gb = hu = None
        if "hurdle" in self.parts:       # étage 1 : bouge ? (variables de dispersion) ; étage 2 : dans quel sens ? (variables de niveau)
            mv = y != 0
            hu = (LogisticRegression(C=self.C, max_iter=400).fit(Z[:, i_sp], mv, sample_weight=w),
                  LogisticRegression(C=self.C, max_iter=400).fit(Z[mv][:, i_loc], y[mv] > 0, sample_weight=w[mv]))
        if "logit" in self.parts:
            lr = LogisticRegression(C=self.C, max_iter=400).fit(Z[:, i_log], cls, sample_weight=w)
        if "trees" in self.parts:
            p = dict(objective="multiclass", num_class=2 * self.m + 1, learning_rate=.04, num_leaves=self.leaves, max_depth=4,
                     min_data_in_leaf=25, lambda_l2=10.0, feature_fraction=.4, bagging_fraction=.7, bagging_freq=1,
                     num_threads=1, verbose=-1)
            A = F.to_numpy(float)
            gb = [lgb.train(p | {"seed": k}, lgb.Dataset(A, cls, weight=w, params=p), self.trees) for k in range(self.seeds)]

        def run(F, s):
            Z = sc(F)
            P, out = np.mean([o.pmf(Z[:, i_loc], Z[:, i_sp], s) for o in ods], axis=0), []
            for name in self.parts:
                if name == "hurdle":
                    a, b = hu[0].predict_proba(Z[:, i_sp])[:, 1], hu[1].predict_proba(Z[:, i_loc])[:, 1]
                    out.append(np.c_[a * (1 - b), 1 - a, a * b])
                    continue
                out.append(cell_mass(P, self.m) if name == "ordinal" else lr.predict_proba(Z[:, i_log]) if name == "logit"
                           else np.mean([m.predict(F.to_numpy(float)) for m in gb], axis=0))
            return P, out
        run.ordinals, run.logit, run.trees, run.scaler = ods, lr, gb, sc
        return run

    @staticmethod
    def _pool(q):
        """Moyenne des log-probabilités."""
        return np.mean([np.log(np.clip(x, 1e-4, 1)) for x in q], axis=0)

    def fit(self, train):
        F, s = features(train, self.scale_halflife)
        ok = train["y_bp"].notna().to_numpy() & (np.arange(len(train)) >= 20)
        F, s, y = F[ok], s[ok].to_numpy(), np.round(train["y_bp"].to_numpy(float)[ok])
        n, self.theta = len(y), np.array([1.0, 0.0, 0.0])
        if self.calibrated and n > self.calib + 250:
            cut = np.linspace(n - self.calib, n, self.folds + 1).astype(int)
            L = np.vstack([self._pool(self._train(F[:a], s[:a], y[:a])(F[a:b], s[a:b])[1]) for a, b in zip(cut, cut[1:])])
            t = np.clip(y[cut[0]:], -self.m, self.m).astype(int) + self.m

            def loss(th):
                q = recalibrate(L, th)
                return -np.log(q[np.arange(len(t)), t]).mean() + self.calib_pen * ((th - [1, 0, 0]) ** 2).sum()
            self.theta = minimize(loss, self.theta, method="L-BFGS-B", bounds=[(.3, 2.5)] + [(-1.5, 1.5) if self.calib_bias else (0, 0)] * 2).x
        self.model = self._train(F, s, y)
        return self

    def distribution(self, X, history):
        """Loi de y (écart à l'ancre) sur GRID : sens calibré x amplitude ordinale sachant le sens."""
        F, s = features(pd.concat([history.tail(WARMUP), X]), self.scale_halflife)
        P, q = self.model(F.loc[X.index], s.loc[X.index].to_numpy())
        target = recalibrate(self._pool(q), self.theta)
        return P * (target / cell_mass(P, self.m))[:, np.clip(GRID, -self.m, self.m) + self.m]

    def predict(self, X, history):
        P = self.distribution(X, history)
        C = np.cumsum(P / P.sum(1, keepdims=True), axis=1)
        med, lo, hi = (GRID[np.argmax(C >= a - 1e-9, axis=1)].astype(float) for a in (.5, .1, .9))
        move = np.round(X["d_iorb"].fillna(0).to_numpy(float))[:, None] + GRID      # variation par rapport à la veille
        return pd.DataFrame({"pred_bp": med, "lo_bp": lo, "hi_bp": hi, "p_down": (P * (move < 0)).sum(1),
                             "p_stable": (P * (move == 0)).sum(1), "p_up": (P * (move > 0)).sum(1)}, index=X.index)


class DirOrdinal(Direction):
    name, label = "dir_ordinal", "Loi au point de base (ordinale)"
    description = ("Probabilité de chaque variation entière en pb : loi de Student découpée au pb, masse en plus sur « aucun "
                   "mouvement », centre et largeur variables. Sens recalibré sur le passé.")
    l2_loc = 0.007


class DirMix(Direction):
    name, label = "dir_mix", "Sens et amplitude combinés"
    description = ("Sens (baisse, stable, hausse) : loi ordinale et petits arbres LightGBM combinés, température recalibrée "
                   "sur le passé. Amplitude : loi ordinale au pb.")
    parts, refit_every = ("ordinal", "trees"), 42
    memories, l2_loc = (250, 1000), 0.01
    trees, calib_bias = 300, False


METHODS = [DirOrdinal, DirMix]
