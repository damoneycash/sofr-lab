"""Modèles linéaires pénalisés et robustes.

Idée : écart à l'ancre = échelle récente x combinaison linéaire de variables (retour à la moyenne, calendrier,
règlements du Trésor, opérations de la Fed). L'échelle suit la volatilité des derniers jours ; les coefficients
restent donc comparables entre un marché calme (2021) et un marché tendu (2019, 2025).
Perte absolue (médiane) ou de Huber, pénalité L2 ou L1, poids exponentiels. Un seul solveur, en numpy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import Method

WARMUP = 400     # lignes de passé nécessaires pour recalculer les variables d'une nouvelle date


def recent_scale(d: pd.DataFrame, halflife: float = 15, floor: float = 0.5, clip: float = 15.0) -> pd.Series:
    """Volatilité récente en pb : moyenne exponentielle des |variations| de l'écart SOFR-IORB jusqu'à J-1."""
    a = d["sofr_lag1_iorb"].diff().abs().clip(upper=clip)
    return (floor + a.ewm(halflife=halflife, min_periods=1).mean()).fillna(floor + 1.0)


def design(d: pd.DataFrame, scale: pd.Series) -> pd.DataFrame:
    """Variables du modèle. Chaque ligne J n'utilise que des colonnes du panel datées de J, ou de lignes antérieures."""
    f = pd.DataFrame(index=d.index)
    y1 = d["sofr_lag1_iorb"].diff()              # surprise de la veille, en pb
    x = d["sofr_lag1_iorb"]
    # 1. Retour à la moyenne, en unités de volatilité
    f["rev_chg1"] = y1 / scale
    f["rev_chg3"] = d["sofr_chg3"] / scale
    f["rev_ma5"] = d["sofr_gap_ma5"] / scale
    f["rev_med20"] = d["sofr_gap_med20"] / scale
    f["rev_med60"] = (x - x.rolling(60, min_periods=20).median()) / scale
    for c, k in (("sofr_p25_gap", "dist_p25"), ("sofr_p75_gap", "dist_p75"), ("sofr_p99_gap", "dist_p99")):
        f[k] = (d[c] - d[c].rolling(20, min_periods=5).median()) / scale
    f["tgcr_gap"] = (d["sofr_tgcr"] - d["sofr_tgcr"].rolling(20, min_periods=5).median()) / scale
    f["effr_chg"] = d["effr_chg1"]
    f["volume_z"] = d["sofr_volume_z"]
    # 2. Calendrier
    for c in ("month_end", "quarter_end", "year_end", "month_start", "quarter_start", "mid_month_settle", "tax_date"):
        f[c] = d[c].astype(float)
    k = d["bdays_to_month_end"]
    f["month_end_m1"], f["month_end_m2_4"] = (k == 1).astype(float), k.between(2, 4).astype(float)
    f["month_day2_3"] = d["bday_of_month"].between(2, 3).astype(float)
    f["after_mid"] = d["mid_month_settle"].shift(1).fillna(0.0)
    f["monday"], f["friday"] = (d["weekday"] == 0).astype(float), (d["weekday"] == 4).astype(float)
    f["long_gap"] = (d["days_since_prev"] > 3).astype(float)
    # 3. Trésor (centaines de Md$)
    f["coupons"], f["bills"] = d["settle_coupons"] / 100, d["settle_bills"] / 100
    f["net_settle"], f["net_next1"] = d["net_settle"] / 100, d["net_settle_next1"] / 100
    f["net_next5"] = d["net_settle_next5"] / 100
    f["coupons_lag1"], f["net_lag1"] = (d[c].shift(1) / 100 for c in ("settle_coupons", "net_settle"))
    f["tga_chg"] = d["tga_chg1"] / 100
    # 4. Fed
    f["rrp_dlog"] = d["rrp_log"].diff()
    f["rrp_chg"] = d["rrp_chg"] / 100
    f["srf"] = np.log1p(d["srf_bn"])
    f["srf_lag"] = np.log1p(d["srf_lag1"])
    # 5. Régime : tension = SOFR haut face à l'IORB, réserves et RRP bas
    tight = (x.rolling(20, min_periods=5).median() / 10).clip(-2, 2)
    f["tight"] = tight
    f["low_rrp"] = -np.log1p(d["rrp_bn"].rolling(5, min_periods=1).mean()) / 5
    f["reserves"] = -d["reserves_bn"] / 1000
    # 6. Interactions calendrier x régime
    for c in ("month_end", "coupons", "net_settle", "month_start"):
        f[f"{c}_x_tight"] = f[c] * tight
        f[f"{c}_x_low_rrp"] = f[c] * f["low_rrp"]
    f["coupons_x_month_end"] = f["coupons"] * f["month_end"]
    f["coupons_x_month_start"] = f["coupons"] * f["month_start"]      # fin de mois un week-end : règlement le 1er
    f["rev_x_month_start"] = f["rev_med20"] * d["month_start"]
    f["rev_x_after_event"] = f["rev_med20"] * (d["bday_of_month"].between(2, 3) | f["after_mid"].eq(1))
    # 7. Saisonnalité adaptative : effet normalisé des 6 derniers mois au même rang de séance (borné)
    z = (y1 / scale.shift(1)).clip(-6, 6)      # surprise de J-1 dans l'échelle connue en J-1
    rank_end = k.where(k <= 9, 100 + d["bday_of_month"])
    prev_rank = rank_end.shift(1)
    # pour le rang de J : moyenne des z observés à ce rang dans le passé
    tab = pd.DataFrame({"rank": prev_rank, "z": z})
    tab["m"] = tab.groupby("rank")["z"].transform(lambda s: s.rolling(6, min_periods=2).mean())
    last, out = {}, np.full(len(d), np.nan)
    for i, (r0, m, r) in enumerate(zip(tab["rank"].to_numpy(), tab["m"].to_numpy(), rank_end.to_numpy())):
        if r0 == r0:
            last[r0] = m
        out[i] = last.get(r, np.nan)
    f["seasonal"] = out
    return f


GROUPS = {
    "retour": ["rev_chg1", "rev_chg3", "rev_ma5", "rev_med20", "rev_med60", "rev_x_month_start", "rev_x_after_event"],
    "distribution": ["dist_p25", "dist_p75", "dist_p99", "tgcr_gap", "effr_chg", "volume_z"],
    "calendrier": ["month_end", "quarter_end", "year_end", "month_start", "quarter_start", "mid_month_settle", "tax_date",
                   "month_end_m1", "month_end_m2_4", "month_day2_3", "after_mid", "monday", "friday", "long_gap", "seasonal"],
    "tresor": ["coupons", "bills", "net_settle", "net_next1", "net_next5", "coupons_lag1", "net_lag1", "tga_chg"],
    "fed": ["rrp_dlog", "rrp_chg", "srf", "srf_lag"],
    "regime": ["tight", "low_rrp", "reserves"],
    "interactions": ["month_end_x_tight", "month_end_x_low_rrp", "coupons_x_tight", "coupons_x_low_rrp", "net_settle_x_tight",
                     "net_settle_x_low_rrp", "month_start_x_tight", "month_start_x_low_rrp", "coupons_x_month_end", "coupons_x_month_start"],
}


def robust_linear(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float, l1: float = 0.0, delta: float = 0.0,
                  pen: np.ndarray | None = None, n_iter: int = 60) -> np.ndarray:
    """Minimise moyenne pondérée de rho(y - Xb) + l2/2 |b|² + l1 |b|_1, par moindres carrés repondérés.

    delta = 0 : valeur absolue (médiane) ; delta > 0 : Huber ; delta = inf : moindres carrés (perte r²/2).
    `pen` : multiplicateur de pénalité par variable (0 pour la constante).
    """
    p = X.shape[1]
    pen = np.ones(p) if pen is None else pen
    w = w / w.sum()
    b, eps = np.zeros(p), 0.05
    v = np.ones(len(y)) if np.isinf(delta) else 1 / np.maximum(np.abs(y), max(delta, eps))
    for it in range(n_iter):
        ridge = pen * (l2 + (l1 / np.maximum(np.abs(b), 1e-4) if l1 and it else l1))
        Xw = X * (w * v)[:, None]
        new = np.linalg.solve(Xw.T @ X + np.diag(ridge + 1e-9), Xw.T @ y)
        done = np.abs(new - b).max() < 1e-4
        b = new
        if not np.isinf(delta):
            v = 1 / np.maximum(np.abs(y - X @ b), max(delta, eps))
        if done and it:
            break
    return b


class LinearRobust(Method):
    """Base paramétrable ; les variantes retenues ne changent que les attributs de classe."""
    family = "linéaire"
    refit_every = 21
    step = 21
    groups = tuple(GROUPS)
    drop: tuple = ()
    delta = 0.0            # en unités de l'échelle ; 0 = médiane, inf = moindres carrés
    l2, l1 = 0.02, 0.0
    halflife = 500         # poids exponentiels, en séances
    window = 0             # fenêtre glissante en séances ; 0 = tout le passé
    scale_halflife = 15
    scale_floor = 0.5
    scaled = True          # False : cible en pb, sans normalisation par la volatilité
    weight_pow = 1.0       # 1 : la perte est comptée en pb ; 0 : en unités de volatilité
    y_clip = 8.0           # borne de la cible, en unités d'échelle
    x_clip = 4.0
    shrink = 1.0           # réduction finale vers 0
    dead_zone = 0.0        # sous ce seuil (pb) la prévision est ramenée à 0
    rounding = False       # arrondi au pb entier
    calib = 500            # résidus passés utilisés pour l'intervalle

    # --- outils -----------------------------------------------------------------------------------------
    def _raw(self, d):
        s = recent_scale(d, self.scale_halflife, self.scale_floor)
        if not self.scaled:
            s = pd.Series(1.0, index=d.index)
        return design(d, s)[self.cols], s

    def _std(self, F):
        Z = ((F - self.med) / self.iqr).clip(-self.x_clip, self.x_clip).fillna(0.0)
        return np.column_stack([np.ones(len(Z)), Z.to_numpy(float)])

    def _solve(self, Z, z, s, n_total):
        age = np.arange(len(z))[::-1]
        w = 0.5 ** (age / self.halflife) * s ** self.weight_pow
        pen = np.r_[0.1, np.ones(Z.shape[1] - 1)]
        return robust_linear(Z, z, w, self.l2, self.l1, self.delta, pen)

    def _post(self, bp):
        bp = self.shrink * bp
        bp = np.where(np.abs(bp) < self.dead_zone, 0.0, bp)
        return np.round(bp) + 0.0 if self.rounding else bp      # + 0.0 : évite « -0 »

    # --- interface --------------------------------------------------------------------------------------
    def fit(self, train):
        self.cols = [c for g in self.groups for c in GROUPS[g] if c not in self.drop]
        F, s = self._raw(train)
        y = train["y_bp"]
        ok = y.notna().to_numpy() & (np.arange(len(y)) >= 20)
        if self.window:
            ok &= np.arange(len(y)) >= len(y) - self.window
        F, s, y = F[ok], s[ok].to_numpy(), y[ok].to_numpy(float)
        # Normalisation robuste : médiane et écart interquartile ; variables rares (indicatrices) non centrées.
        self.med, q = F.median(), F.quantile(.75) - F.quantile(.25)
        rare = q < 1e-9
        sd = F.std().replace(0, 1.0).fillna(1.0)
        self.iqr = (q / 1.349).where(~rare, 1.0)
        self.iqr = self.iqr.where(rare | (self.iqr > .1 * sd), sd)
        self.med = self.med.fillna(0.0)
        Z = self._std(F)
        z = np.clip(y / s, -self.y_clip, self.y_clip)
        self.coef = self._solve(Z, z, s, len(z))
        # Intervalle : résidus hors échantillon du passé (modèle ajusté sans les `calib` dernières séances),
        # séparés entre jours à événement (fin/début de mois, règlement de coupons) et jours ordinaires.
        n = len(z) - self.calib
        first = n if n > 250 else 0
        b = self._solve(Z[:n], z[:n], s[:n], n) if first else self.coef
        self.oos = pd.DataFrame({"raw": Z[first:] @ b * s[first:], "y": y[first:], "s": s[first:],
                                 "event": self._event(train[ok].iloc[first:])}, index=F.index[first:])
        self.q = self._quantiles(self.oos, self._post(self.oos["raw"].to_numpy()))
        return self

    @staticmethod
    def _quantiles(o, bp):
        res = ((o["y"] - bp) / o["s"]).to_numpy()
        ev = o["event"].to_numpy()
        return {k: np.quantile(res[ev == k] if (ev == k).sum() >= 30 else res, [.1, .9]) for k in (False, True)}

    @staticmethod
    def _event(d):
        return ((d["bdays_to_month_end"] <= 1) | (d["bday_of_month"] <= 3) | (d["settle_coupons"] > 0)).to_numpy()

    def predict(self, X, history):
        d = pd.concat([history.tail(WARMUP), X])
        F, s = self._raw(d)
        F, s = F.loc[X.index], s.loc[X.index].to_numpy()
        raw = self._std(F) @ self.coef * s
        bp = self._post(raw)
        q = np.array([self.q[bool(k)] for k in self._event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": bp + q[:, 0] * s, "hi_bp": bp + q[:, 1] * s, "raw_bp": raw}, index=X.index)

    def coefficients(self) -> pd.Series:
        """Effet, en unités de volatilité, d'un écart-type robuste (ou de l'indicatrice)."""
        return pd.Series(self.coef[1:], index=self.cols)


class LinearBlend(LinearRobust):
    """Moyenne de plusieurs réglages voisins : aucun réglage ne domine nettement, la moyenne réduit la variance."""
    members: tuple = ()
    rounding = True

    def fit(self, train):
        self.models = [type("M", (LinearRobust,), dict(kw, calib=self.calib))().fit(train) for kw in self.members]
        o = self.models[0].oos.copy()
        o["raw"] = np.mean([m.oos["raw"] for m in self.models], axis=0)
        o["s"] = np.mean([m.oos["s"] for m in self.models], axis=0)
        self.oos, self.q = o, self._quantiles(o, self._post(o["raw"].to_numpy()))
        return self

    def predict(self, X, history):
        d = pd.concat([history.tail(WARMUP), X])
        raw = np.mean([m.predict(X, history)["raw_bp"] for m in self.models], axis=0)
        s = np.mean([m._raw(d)[1].loc[X.index] for m in self.models], axis=0)
        bp = self._post(raw)
        q = np.array([self.q[bool(k)] for k in self._event(X)])
        return pd.DataFrame({"pred_bp": bp, "lo_bp": bp + q[:, 0] * s, "hi_bp": bp + q[:, 1] * s, "raw_bp": raw}, index=X.index)

    def coefficients(self) -> pd.Series:
        return pd.concat([m.coefficients() for m in self.models], axis=1).mean(axis=1)


class LinearHuberFinal(LinearRobust):
    name, label = "linear_huber", "Linéaire robuste (Huber + Ridge)"
    description = ("Régression linéaire à perte de Huber et pénalité Ridge, variables normalisées par la volatilité récente, "
                   "interactions calendrier x régime, prévision arrondie au pb.")
    delta, l2, scale_halflife, rounding = 1.0, 0.05, 15, True


class LinearBlendFinal(LinearBlend):
    name, label = "linear_blend", "Linéaire robuste combiné"
    description = ("Moyenne de quatre régressions de Huber pénalisées (deux échelles de volatilité, deux mémoires), "
                   "arrondie au pb.")
    members = tuple(dict(delta=1.0, l2=0.05, scale_halflife=h, halflife=m) for h in (8, 20) for m in (250, 1000))


METHODS = [LinearHuberFinal, LinearBlendFinal]
