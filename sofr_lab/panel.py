"""Construction du panel point-in-time.

Convention : prévision du SOFR effectif au jour J, avec l'information disponible à 16h30 (New York) le jour J.
Le SOFR de J est publié le lendemain ouvré vers 8h00.

Disponibilité retenue (prudente) :
- SOFR, TGCR, BGCR, EFFR, OBFR (taux, percentiles, volumes) : jusqu'à J-1, publiés le matin de J ;
- IORB, IOER, fourchette cible, taux ON RRP : valeur EN VIGUEUR le jour J, annoncée au plus tard la veille ;
- ON RRP et opérations repo de la Fed : jour J (résultats publiés avant 15h) ;
- compte du Trésor (TGA, Daily Treasury Statement) : J-2 ;
- règlements et remboursements du Trésor au jour J : calendrier annoncé avant J (montants offerts) ;
- rendements Treasury, papier commercial, VIX : J-2 ;
- bilan hebdomadaire de la Fed (H.4.1, mercredi, publié jeudi 16h30, vendredi si férié) : à partir du jour ouvré suivant.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import sources
from .calendar import BDAY, calendar_features, next_fixing_date

PROCESSED = sources.ROOT / "data" / "processed" / "panel.csv"
TARGET = "sofr"           # niveau du SOFR en %, jour J
ANCHOR = "anchor"         # SOFR(J-1) + variation de l'IORB effective en J
Y = "y_bp"                # cible de modélisation : (SOFR(J) - ancre) en pb
NON_FEATURES = [TARGET, ANCHOR, Y, "sofr_change_bp"]

FEATURE_GROUPS = {
    "sofr": ["sofr_lag1_iorb", "sofr_chg1", "sofr_chg2", "sofr_chg3", "sofr_chg5", "sofr_gap_ma5", "sofr_gap_ma10", "sofr_gap_ma20",
             "sofr_gap_med20", "sofr_vol5", "sofr_vol20", "sofr_absmax5", "sofr_same_dom_effect"],
    "distribution": ["sofr_p99_gap", "sofr_p75_gap", "sofr_p25_gap", "sofr_p1_gap", "sofr_iqr", "sofr_skew",
                     "sofr_volume_z", "sofr_volume_chg", "tgcr_volume_chg", "bgcr_volume_share"],
    "repo": ["sofr_tgcr", "sofr_bgcr", "bgcr_tgcr", "tgcr_iorb", "tgcr_chg1", "bgcr_chg1", "tgcr_p99_gap"],
    "policy": ["d_iorb", "d_target", "effr_iorb", "effr_chg1", "obfr_effr", "effr_p99_gap", "effr_volume_chg",
               "sofr_effr", "sofr_rrp_rate", "iorb_target_pos", "sofr_target_pos", "iorb_level"],
    "fed_ops": ["rrp_bn", "rrp_chg", "rrp_chg5", "rrp_log", "srf_bn", "srf_lag1", "fed_repo_net"],
    "treasury_supply": ["settle_total", "settle_bills", "settle_coupons", "mature_total", "net_settle", "net_bills",
                        "net_coupons", "net_settle_5d", "net_settle_next1", "net_settle_next5", "tga_bn", "tga_chg1", "tga_chg5"],
    "balance_sheet": ["reserves_bn", "reserves_chg4w", "reserves_ratio", "fed_assets_chg4w", "other_rrp_bn"],
    "market": ["bill1m_iorb", "bill3m_iorb", "y2_iorb", "slope_10y2y", "cp30_iorb", "vix", "vix_chg5"],
    "calendar": ["month_end", "quarter_end", "year_end", "month_start", "quarter_start", "year_start",
                 "bdays_to_month_end", "bday_of_month", "mid_month_settle", "weekday", "days_since_prev", "days_to_next",
                 "month", "tax_date", "days_to_fomc", "days_since_fomc", "after_month_end_reversal", "last_month_end_jump"],
}
FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]


def _asof(idx, s: pd.Series, delay_days: int) -> pd.Series:
    """Dernière observation publiée au plus tard le jour J, délai calendaire ajouté à la date d'observation."""
    s = s.dropna().sort_index()
    a = pd.DataFrame({"t": s.index + pd.Timedelta(days=delay_days), "v": s.to_numpy()})
    out = pd.merge_asof(pd.DataFrame({"t": idx}), a, on="t")["v"]
    return pd.Series(out.to_numpy(), index=idx)


def _policy_catch_up(raw: dict, idx: pd.DatetimeIndex, iorb: pd.Series) -> pd.Series:
    """Si FRED n'a pas encore l'IORB du jour J, lit la décision de la Fed dans le taux de sa facilité repo.

    Ce taux est affiché par la NY Fed à 8h15 le jour J et bouge en même temps que l'IORB.
    Sans effet sur l'historique : seules les dates postérieures au dernier IORB connu sont concernées.
    """
    out = pd.Series(0.0, index=idx)
    late = idx > iorb.index[-1]
    if not late.any():
        return out
    o = raw["nyfed_repo_ops"]
    o = o[o["type"].eq("Repo") & o["term"].eq("Overnight")]
    rate = pd.to_numeric(o["details"].astype(str).str.extract(r"Treasury:[^:]*:([\d.]+)")[0], errors="coerce")
    rate = rate.groupby(pd.to_datetime(o["op"])).max().dropna().sort_index()
    base = rate[: iorb.index[-1]]
    if base.empty:
        return out
    now = _asof(idx[late], rate, 0)
    out[late] = (now - base.iloc[-1]).round(4).fillna(0.0).to_numpy()
    return out


def h41_available(obs: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Premier jour où le bilan du mercredi est utilisable à 16h30 : lendemain ouvré de sa publication."""
    release = [d + BDAY for d in obs]  # jeudi, ou vendredi si le jeudi est férié
    return pd.DatetimeIndex([d + BDAY for d in release])


def _treasury_flows(raw: dict, idx: pd.DatetimeIndex) -> pd.DataFrame:
    cols = ["cusip", "security_type", "auction_date", "announcemt_date", "issue_date", "maturity_date", "offering_amt", "total_accepted"]
    a = raw["treasury_auctions"].reindex(columns=cols)
    t = raw.get("treasurydirect_recent", pd.DataFrame()).reindex(columns=cols)
    a = pd.concat([a, t])
    for c in ("announcemt_date", "issue_date", "maturity_date"):
        a[c] = pd.to_datetime(a[c], errors="coerce")
    for c in ("offering_amt", "total_accepted"):
        a[c] = pd.to_numeric(a[c], errors="coerce")
    a = a.dropna(subset=["issue_date"]).sort_values(["offering_amt"], na_position="last")
    a = a.groupby(["cusip", "issue_date"], as_index=False).first()
    # Adjudication reportée : même titre et même annonce, seul le dernier règlement compte.
    dup = a["announcemt_date"].notna() & a.duplicated(["cusip", "announcemt_date"], keep="last")
    a = a[~dup]
    # Montant offert : connu dès l'annonce, donc sans fuite ; montant alloué en secours et pour les échéances.
    a["issue_amt"] = a["offering_amt"].fillna(a["total_accepted"]) / 1e9
    a["mat_amt"] = a["total_accepted"].fillna(a["offering_amt"]) / 1e9
    a["bill"] = a["security_type"].eq("Bill")
    grid = pd.date_range(idx.min(), idx.max() + pd.Timedelta(days=20), freq=BDAY)

    def flow(date_col, amt, mask):
        s = a[mask & a[date_col].between(grid[0], grid[-1])]
        # un paiement tombant un jour non ouvré est réglé le jour ouvré suivant
        pos = grid.searchsorted(s[date_col])
        return pd.Series(s[amt].to_numpy()).groupby(grid[pos]).sum().reindex(grid, fill_value=0.0)

    f = pd.DataFrame(index=grid)
    f["settle_bills"], f["settle_coupons"] = flow("issue_date", "issue_amt", a.bill), flow("issue_date", "issue_amt", ~a.bill)
    mb, mc = flow("maturity_date", "mat_amt", a.bill), flow("maturity_date", "mat_amt", ~a.bill)
    f["settle_total"], f["mature_total"] = f.settle_bills + f.settle_coupons, mb + mc
    f["net_bills"], f["net_coupons"] = f.settle_bills - mb, f.settle_coupons - mc
    f["net_settle"] = f.net_bills + f.net_coupons
    f["net_settle_5d"] = f.net_settle.rolling(5, min_periods=1).sum()

    # Règlements futurs : seulement les titres déjà annoncés STRICTEMENT avant J.
    iss = a.dropna(subset=["announcemt_date"])
    ip, mp = grid.searchsorted(iss.issue_date), grid.searchsorted(a.maturity_date.fillna(pd.Timestamp("2200-01-01")))
    ann = iss.announcemt_date.to_numpy()
    mat_ann = a.announcemt_date.fillna(pd.Timestamp("1900-01-01")).to_numpy()
    n1, n5 = [], []
    ia, ma = iss.issue_amt.fillna(0).to_numpy(), a.mat_amt.fillna(0).to_numpy()
    for k, day in enumerate(grid):
        known = ann < np.datetime64(day)
        due = mat_ann < np.datetime64(day)
        n1.append(ia[known & (ip == k + 1)].sum() - ma[due & (mp == k + 1)].sum())
        n5.append(ia[known & (ip > k) & (ip <= k + 5)].sum() - ma[due & (mp > k) & (mp <= k + 5)].sum())
    f["net_settle_next1"], f["net_settle_next5"] = n1, n5
    return f.reindex(idx)


def build_panel(raw: dict[str, pd.DataFrame] | None = None, live: bool = True) -> pd.DataFrame:
    """Une ligne par fixing. Avec live=True, ajoute la ligne du prochain fixing (cible inconnue)."""
    raw = raw or sources.load_raw()
    r = raw["nyfed_rates"].assign(date=lambda d: pd.to_datetime(d["date"]))
    R = {s: g.set_index("date").sort_index() for s, g in r.groupby("series")}
    sofr = R["sofr"]["rate"]
    idx = sofr.index
    if live:
        idx = idx.append(pd.DatetimeIndex([next_fixing_date(idx[-1])]))
    p = pd.DataFrame(index=idx)
    p.index.name = "date"
    p[TARGET] = sofr.reindex(idx)

    fred = {k: g.assign(date=pd.to_datetime(g["date"])).set_index("date")["value"].sort_index() for k, g in raw["fred"].groupby("id")}
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    iorb_s = pd.concat([x for x in (fred.get("IOER", empty)[:"2021-07-28"], fred.get("IORB", empty)["2021-07-29":]) if len(x)])
    iorb = _asof(idx, iorb_s, 0) + _policy_catch_up(raw, idx, iorb_s)
    hi, lo = _asof(idx, fred["DFEDTARU"], 0), _asof(idx, fred["DFEDTARL"], 0)

    def prev(series: str, col: str) -> pd.Series:
        """Dernière valeur strictement antérieure à J."""
        s = R[series][col].dropna()
        pos = s.index.searchsorted(idx, side="left") - 1
        return pd.Series(np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan), index=idx)

    L = p[TARGET].shift(1)
    d_iorb = iorb.diff().fillna(0.0)
    p[ANCHOR] = L + d_iorb
    p[Y] = ((p[TARGET] - p[ANCHOR]) * 100).round(6)
    p["sofr_change_bp"] = ((p[TARGET] - L) * 100).round(6)

    # Écart SOFR-IORB : neutralise le niveau des taux directeurs. Toutes les valeurs en pb.
    x = (p[TARGET] - iorb) * 100
    xl = x.shift(1)
    p["sofr_lag1_iorb"] = xl
    for k in (1, 2, 3, 5):
        p[f"sofr_chg{k}"] = xl - xl.shift(k)
    for w in (5, 10, 20):
        p[f"sofr_gap_ma{w}"] = xl - xl.rolling(w).mean()
    p["sofr_gap_med20"] = xl - xl.rolling(20).median()
    dx = xl.diff()
    p["sofr_vol5"], p["sofr_vol20"] = dx.rolling(5).std(), dx.rolling(20).std()
    p["sofr_absmax5"] = dx.abs().rolling(5).max()
    dom = calendar_features(idx)["bdays_to_month_end"]
    p["sofr_same_dom_effect"] = p[Y].groupby(dom).transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())

    s1 = {c: prev("sofr", c) for c in ("rate", "p1", "p25", "p75", "p99", "volume_bn")}
    for q in ("p99", "p75", "p25", "p1"):
        p[f"sofr_{q}_gap"] = (s1[q] - s1["rate"]) * 100
    p["sofr_iqr"] = (s1["p75"] - s1["p25"]) * 100
    p["sofr_skew"] = (s1["p99"] + s1["p1"] - 2 * s1["rate"]) * 100
    lv = np.log(s1["volume_bn"])
    p["sofr_volume_z"] = (lv - lv.rolling(60, min_periods=20).mean()) / lv.rolling(60, min_periods=20).std()
    p["sofr_volume_chg"] = lv.diff() * 100
    p["tgcr_volume_chg"] = np.log(prev("tgcr", "volume_bn")).diff() * 100
    p["bgcr_volume_share"] = prev("bgcr", "volume_bn") / s1["volume_bn"]

    tg, bg, ef, ob = (prev(s, "rate") for s in ("tgcr", "bgcr", "effr", "obfr"))
    il = iorb.shift(1)
    p["sofr_tgcr"], p["sofr_bgcr"], p["bgcr_tgcr"] = (L - tg) * 100, (L - bg) * 100, (bg - tg) * 100
    p["tgcr_iorb"] = (tg - il) * 100
    p["tgcr_chg1"], p["bgcr_chg1"] = p.tgcr_iorb.diff(), ((bg - il) * 100).diff()
    p["tgcr_p99_gap"] = (prev("tgcr", "p99") - tg) * 100

    p["d_iorb"], p["d_target"] = d_iorb * 100, hi.diff().fillna(0) * 100
    p["effr_iorb"] = (ef - il) * 100
    p["effr_chg1"] = p.effr_iorb.diff()
    p["obfr_effr"] = (ob - ef) * 100
    p["effr_p99_gap"] = (prev("effr", "p99") - ef) * 100
    p["effr_volume_chg"] = np.log(prev("effr", "volume_bn")).diff() * 100
    p["sofr_effr"] = (L - ef) * 100
    p["iorb_level"] = iorb
    p["iorb_target_pos"] = (iorb - lo) * 100
    p["sofr_target_pos"] = (p[ANCHOR] - lo) * 100

    ops = raw["nyfed_repo_ops"].copy()
    ops["op"] = pd.to_datetime(ops["op"])
    ops["accepted"] = pd.to_numeric(ops["accepted"], errors="coerce") / 1e9
    on = ops[ops["term"].eq("Overnight")]
    is_rrp = on["type"].eq("Reverse Repo")
    # petites opérations de test (< 0,1 Md$ hors facilité quotidienne) sans effet sur les sommes
    rrp = on[is_rrp].groupby("op")["accepted"].sum(min_count=1)  # résultat absent = inconnu, pas zéro
    srf = ops[ops["type"].eq("Repo")].groupby("op")["accepted"].sum()
    award = on[is_rrp & on["accepted"].gt(0)].copy()
    award["rate"] = pd.to_numeric(award["details"].astype(str).str.extract(r":([\d.]+)$")[0], errors="coerce")
    award.loc[award["rate"].isna(), "rate"] = pd.to_numeric(
        award["details"].astype(str).str.extract(r"^[^:]*:[^:]*:([\d.]+)")[0], errors="coerce")
    rrp_known = _asof(idx, rrp, 0)          # si l'opération du jour n'est pas encore publiée : dernière connue
    p["rrp_bn"], p["rrp_log"] = rrp_known, np.log1p(rrp_known)
    p["rrp_chg"], p["rrp_chg5"] = rrp_known.diff(), rrp_known.diff(5)
    srf_known = srf.reindex(idx).fillna(0.0)
    p["srf_bn"], p["srf_lag1"] = srf_known, srf_known.shift(1).fillna(0)
    p["fed_repo_net"] = srf_known - rrp_known
    p["sofr_rrp_rate"] = (p[ANCHOR] - _asof(idx, award.groupby("op")["rate"].median(), 0)) * 100

    p = p.join(_treasury_flows(raw, idx))
    t = raw["treasury_tga"].assign(date=lambda d: pd.to_datetime(d["date"]))
    for c in ("open", "close"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    old = t[t["type"].isin(["Federal Reserve Account", "Treasury General Account (TGA)"])].set_index("date")["close"]
    new = t[t["type"].str.contains("Closing Balance")].set_index("date")["open"]
    tga = pd.concat([old, new]).sort_index()
    tga = tga[~tga.index.duplicated(keep="last")] / 1e3

    def lag2(s: pd.Series) -> pd.Series:
        """Valeur au plus tard de J-2 (deux séances avant J)."""
        cut = pd.DatetimeIndex([d - 2 * BDAY for d in idx])
        s = s.dropna().sort_index()
        pos = s.index.searchsorted(cut, side="right") - 1
        return pd.Series(np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan), index=idx)

    p["tga_bn"] = lag2(tga)
    p["tga_chg1"], p["tga_chg5"] = p.tga_bn.diff(), p.tga_bn.diff(5)

    def weekly(s: pd.Series) -> pd.Series:
        s = s.dropna()
        return _asof(idx, pd.Series(s.to_numpy(), index=h41_available(s.index)), 0)

    wk = {k: weekly(fred[k] / 1e3) for k in ("WRESBAL", "WALCL", "WLRRAL")}  # millions -> milliards
    wk4 = {k: weekly(fred[k].diff(4) / 1e3) for k in ("WRESBAL", "WALCL")}
    p["reserves_bn"], p["reserves_chg4w"] = wk["WRESBAL"], wk4["WRESBAL"]
    p["reserves_ratio"] = wk["WRESBAL"] / wk["WALCL"]
    p["fed_assets_chg4w"], p["other_rrp_bn"] = wk4["WALCL"], wk["WLRRAL"]

    m = {k: lag2(fred[k]) for k in ("DGS1MO", "DGS3MO", "DGS2", "DGS10", "DCPN30", "VIXCLS")}
    for name, k in [("bill1m_iorb", "DGS1MO"), ("bill3m_iorb", "DGS3MO"), ("y2_iorb", "DGS2"), ("cp30_iorb", "DCPN30")]:
        p[name] = (m[k] - iorb) * 100
    p["slope_10y2y"], p["vix"], p["vix_chg5"] = (m["DGS10"] - m["DGS2"]) * 100, m["VIXCLS"], m["VIXCLS"].diff(5)

    cal = calendar_features(idx)
    p = p.join(cal)
    yl = p[Y].shift(1)
    p["after_month_end_reversal"] = np.where(cal["month_start"].eq(1), yl, 0.0)
    p["last_month_end_jump"] = p[Y].where(cal["month_end"].eq(1)).shift(1).ffill()
    return p[[TARGET, ANCHOR, Y, "sofr_change_bp"] + FEATURES].copy()


def load_panel(path: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], index_col="date")
