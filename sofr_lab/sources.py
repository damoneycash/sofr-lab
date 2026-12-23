"""Clients des API publiques officielles (sans clé) et cache local de secours.

Sources : NY Fed Markets API, FRED, Treasury Fiscal Data, TreasuryDirect.
Chaque client renvoie un tableau aux colonnes stables, identiques à celles de data/raw/*.csv.
Le cache n'est jamais la source primaire : il sert de secours si une API est indisponible.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger("sofr_lab.sources")
ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.getenv("SOFR_LAB_RAW", ROOT / "data" / "raw"))
NYFED = "https://markets.newyorkfed.org/api"
FISCAL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
TD = "https://www.treasurydirect.gov/TA_WS/securities"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_IDS = ["IORB", "IOER", "DFEDTARU", "DFEDTARL", "WRESBAL", "WTREGEN", "WALCL", "WLRRAL", "TREAST",
            "DGS1MO", "DGS3MO", "DGS1", "DGS2", "DGS10", "DTB4WK", "DTB3", "VIXCLS", "DCPN30"]
_session = requests.Session()
_session.headers["User-Agent"] = "sofr-lab/1.0 (research)"


def _safe(exc: Exception) -> str:
    """Message d'erreur sans clé d'API : l'URL d'une requête FRED la contient."""
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", str(exc))


def _get(url: str, params: dict | None = None, tries: int = 3) -> requests.Response:
    for attempt in range(tries):
        try:
            r = _session.get(url, params=params, timeout=(10, 40))
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == tries - 1 or (code and code < 500 and code != 429):
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_nyfed_rates(start: str = "2016-01-01") -> pd.DataFrame:
    """Le SOFR est indispensable ; une autre série en panne garde sa dernière valeur connue."""
    frames, failed = [], []
    for market, series in [("secured", "sofr"), ("secured", "tgcr"), ("secured", "bgcr"),
                           ("unsecured", "effr"), ("unsecured", "obfr")]:
        # Sans `type=rate` : ce paramètre supprime les volumes de la réponse.
        try:
            f = pd.DataFrame(_get(f"{NYFED}/rates/{market}/{series}/search.json",
                                  {"startDate": start, "endDate": date.today().isoformat()}).json().get("refRates", []))
            if f.empty:
                raise ValueError(f"série {series} vide")
        except (requests.RequestException, ValueError) as exc:
            if series == "sofr":
                raise
            log.warning("série %s indisponible : %s", series, _safe(exc))
            failed.append(series)
            continue
        out = pd.DataFrame({"series": series, "date": f["effectiveDate"]})
        for new, old in {"rate": "percentRate", "p1": "percentPercentile1", "p25": "percentPercentile25",
                         "p75": "percentPercentile75", "p99": "percentPercentile99",
                         "volume_bn": "volumeInBillions", "target_lo": "targetRateFrom",
                         "target_hi": "targetRateTo"}.items():
            out[new] = pd.to_numeric(f[old], errors="coerce") if old in f else float("nan")
        out["revision"] = f.get("revisionIndicator")
        frames.append(out)
    out = pd.concat(frames).sort_values(["series", "date"]).reset_index(drop=True)
    out.attrs["failed"] = failed
    return out


def fetch_nyfed_repo_ops(start: str = "2018-01-01") -> pd.DataFrame:
    rows, lo, end = [], pd.Timestamp(start), pd.Timestamp(date.today())
    while lo <= end:
        hi = min(lo + pd.Timedelta(days=180), end)
        ops = _get(f"{NYFED}/rp/results/search.json",
                   {"startDate": lo.date().isoformat(), "endDate": hi.date().isoformat()}).json()
        for o in ops.get("repo", {}).get("operations", []):
            rows.append({
                "id": o.get("operationId"), "op": o.get("operationDate"), "settle": o.get("settlementDate"),
                "mat": o.get("maturityDate"), "type": o.get("operationType"), "term": o.get("term"),
                "days": o.get("termCalenderDays"), "rel": o.get("releaseTime"), "close": o.get("closeTime"),
                "upd": o.get("lastUpdated"), "submitted": o.get("totalAmtSubmitted"),
                "accepted": o.get("totalAmtAccepted"), "cpty": o.get("acceptedCpty"),
                "details": "|".join(f"{d.get('securityType')}:{d.get('amtAccepted', '')}:"
                                    f"{d.get('percentOfferingRate', '')}:{d.get('percentAwardRate', '')}"
                                    for d in o.get("details", []))})
        lo = hi + pd.Timedelta(days=1)
    return pd.DataFrame(rows).drop_duplicates(["id", "op"]).reset_index(drop=True)


def fetch_nyfed_soma(start: str = "2017-06-01") -> pd.DataFrame:
    f = pd.DataFrame(_get(f"{NYFED}/soma/summary.json").json()["soma"]["summary"])
    return f.loc[f["asOfDate"] >= start, ["asOfDate", "bills", "notesbonds", "mbs"]].reset_index(drop=True)


FRED_REQUIRED = {"IORB", "DFEDTARU", "DFEDTARL"}


def fetch_fred(start: str = "2017-06-01", ids: list[str] | None = None) -> pd.DataFrame:
    """Seules les séries de politique monétaire sont bloquantes ; les autres gardent leur dernière valeur connue."""
    key, frames, failed = os.getenv("FRED_API_KEY"), [], []
    for sid in ids or FRED_IDS:
        if sid == "IOER" and start > "2021-07-28":
            continue  # série arrêtée, remplacée par l'IORB
        try:
            if key:
                obs = _get(FRED_API, {"series_id": sid, "api_key": key, "file_type": "json",
                                      "observation_start": start}).json()["observations"]
                f = pd.DataFrame(obs)[["date", "value"]] if obs else pd.DataFrame(columns=["date", "value"])
            else:
                f = pd.read_csv(io.StringIO(_get(FRED_CSV, {"id": sid, "cosd": start}).text))
                f.columns = ["date", "value"]
            f["value"] = pd.to_numeric(f["value"], errors="coerce")
            f = f.dropna(subset=["value"])
            if f.empty:
                raise ValueError(f"série {sid} vide")
        except (requests.RequestException, ValueError, KeyError) as exc:
            if sid in FRED_REQUIRED:
                raise
            log.warning("série FRED %s indisponible : %s", sid, _safe(exc))
            failed.append(sid)
            continue
        f.insert(0, "id", sid)
        frames.append(f)
    out = pd.concat(frames).reset_index(drop=True)
    out.attrs["failed"] = failed
    return out


def _fiscal(path: str, params: dict) -> pd.DataFrame:
    rows, page, pages = [], 1, 1
    while page <= pages:
        d = _get(f"{FISCAL}/{path}", {**params, "page[size]": 10000, "page[number]": page}).json()
        rows += d["data"]
        pages, page = int(d["meta"]["total-pages"]), page + 1
    return pd.DataFrame(rows).replace("null", None)


def fetch_treasury_tga(start: str = "2017-10-01") -> pd.DataFrame:
    f = _fiscal("v1/accounting/dts/operating_cash_balance",
                {"filter": f"record_date:gte:{start}", "sort": "record_date"})
    return f[["record_date", "account_type", "open_today_bal", "close_today_bal"]].set_axis(
        ["date", "type", "open", "close"], axis=1)


AUCTION_COLS = ["cusip", "security_type", "security_term", "announcemt_date", "auction_date", "issue_date",
                "maturity_date", "offering_amt", "total_accepted", "soma_accepted", "bid_to_cover_ratio",
                "high_investment_rate", "high_yield", "reopening", "cash_management_bill_cmb"]


def fetch_treasury_auctions(start: str = "2018-03-01") -> pd.DataFrame:
    return _fiscal("v1/accounting/od/auctions_query", {
        "filter": f"maturity_date:gte:{start}", "sort": "issue_date", "fields": ",".join(AUCTION_COLS)})[AUCTION_COLS]


def fetch_treasurydirect_recent(days: int = 120) -> pd.DataFrame:
    """Annonces récentes : comble le retard de publication de Fiscal Data sur les adjudications."""
    rows = []
    # L'ordre compte : la dernière ligne l'emporte en cas de doublon, or `upcoming` n'a pas encore de montant.
    for src, q in [("upcoming", {}), ("announced", {"days": days}), ("auctioned", {"days": days})]:
        for x in _get(f"{TD}/{src}", {"format": "json", **q}).json():
            rows.append({"src": src, "cusip": x.get("cusip"), "security_type": x.get("securityType"),
                         "security_term": x.get("securityTerm"),
                         **{c: (x.get(k) or "")[:10] or None for c, k in
                            [("announcemt_date", "announcementDate"), ("auction_date", "auctionDate"),
                             ("issue_date", "issueDate"), ("maturity_date", "maturityDate")]},
                         "offering_amt": x.get("offeringAmount") or None, "total_accepted": x.get("totalAccepted") or None,
                         "soma_accepted": x.get("somaAccepted") or None,
                         "bid_to_cover_ratio": x.get("bidToCoverRatio") or None, "reopening": x.get("reopening"),
                         "cash_management_bill_cmb": x.get("cashManagementBillCMB")})
    return pd.DataFrame(rows)


# Une adjudication reportée change de date de règlement : la clé est donc l'annonce, pas le règlement.
# nom -> (fonction, colonnes clés de fusion, colonne date, recouvrement incrémental en jours ; None = tout recharger)
SOURCES = {
    "nyfed_rates": (fetch_nyfed_rates, ["series", "date"], "date", 30),
    "nyfed_repo_ops": (fetch_nyfed_repo_ops, ["id", "op"], "op", 10),
    "nyfed_soma": (fetch_nyfed_soma, ["asOfDate"], "asOfDate", 60),
    "fred": (fetch_fred, ["id", "date"], "date", 45),
    "treasury_tga": (fetch_treasury_tga, ["date", "type"], "date", 20),
    "treasury_auctions": (fetch_treasury_auctions, ["cusip", "issue_date"], None, None),
    "treasurydirect_recent": (fetch_treasurydirect_recent, ["cusip", "announcemt_date"], None, None),
}


def load_raw(raw: Path = RAW) -> dict[str, pd.DataFrame]:
    return {n: pd.read_csv(raw / f"{n}.csv", low_memory=False) for n in SOURCES if (raw / f"{n}.csv").exists()}


def refresh(raw: Path = RAW, full: bool = False, only: list[str] | None = None) -> dict[str, dict]:
    """Interroge les API (toutes, ou seulement `only`), fusionne avec l'historique et enregistre.

    Renvoie l'état de chaque source. Fiscal Data est rechargé en entier, donc remplacé sans fusion."""
    raw.mkdir(parents=True, exist_ok=True)
    previous = raw / "status.json"
    status: dict[str, dict] = json.loads(previous.read_text(encoding="utf-8")) if only and previous.exists() else {}
    for name, (fn, keys, dcol, overlap) in SOURCES.items():
        if only and name not in only:
            continue
        path = raw / f"{name}.csv"
        old = pd.read_csv(path, low_memory=False) if path.exists() else None
        try:
            if old is None or full or overlap is None:
                new = fn()
            else:
                start = pd.Timestamp(old[dcol].max()) - timedelta(days=overlap)
                new = fn(start=start.date().isoformat())
            if new.empty:
                raise ValueError("réponse vide")
            failed = new.attrs.get("failed", [])
            if failed and (old is None or full):
                log.warning("%s : historique incomplet pour %s", name, ", ".join(failed))
            new.attrs = {}
            merged = new if old is None or name == "treasury_auctions" else pd.concat([old, new.reindex(columns=old.columns)])
            merged = merged.drop_duplicates(keys, keep="last")
            tmp = path.with_suffix(".tmp")
            merged.sort_values(keys).to_csv(tmp, index=False)
            tmp.replace(path)
            status[name] = {"ok": True, "rows": len(merged), "last": str(merged[dcol].max()) if dcol else None}
            if failed:
                status[name]["partial"] = failed
        except Exception as exc:  # une API en panne ne doit pas arrêter le site
            log.warning("source %s indisponible : %s", name, _safe(exc))
            status[name] = {"ok": False, "error": type(exc).__name__, "rows": 0 if old is None else len(old),
                            "last": None if old is None or not dcol else str(old[dcol].max())}
        status[name]["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (raw / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(refresh(), indent=2))
