"""Cycle autonome : API -> panel -> méthodes -> prévision -> journal. Tourne dans un fil d'arrière-plan."""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from sofr_lab import sources
from sofr_lab.calendar import BDAY, FOMC
from sofr_lab.evaluation import direction
from sofr_lab.panel import ANCHOR, FEATURE_GROUPS, TARGET, Y, build_panel

from . import clock, insight
from .catalog import REFERENCE, Catalog, clean, registry
from .journal import Journal

log = logging.getLogger("web.engine")
HIDDEN = [TARGET, Y, "sofr_change_bp"]
FULL_EVERY = timedelta(hours=3)

# Retard normal de la dernière donnée, en jours ouvrés. Noms et descriptions : web/static/i18n, clés source.<nom>.
# Tous les messages destinés au visiteur partent en codes : c'est la page qui les écrit, dans sa langue.
NORMAL_AGE = {"nyfed_rates": 2, "nyfed_repo_ops": 1, "nyfed_soma": 7, "fred": 3, "treasury_tga": 4, "treasury_auctions": 10, "treasurydirect_recent": 5}
# Au-delà de ce retard (jours ouvrés), la prévision est signalée comme incomplète.
DEGRADED_AFTER = {"nyfed_repo_ops": 3, "fred": 5, "treasury_tga": 6}
ISSUANCE_MAX_AGE, ISSUANCE_MAX_GAP = 3, 5   # le Trésor annonce au moins deux fois par semaine
DATE_COLS = {"treasury_auctions": "announcemt_date", "treasurydirect_recent": "announcemt_date"}


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows : l'atelier est peut-être en train de lire le fichier
            if attempt == 19:
                raise
            time.sleep(.25)



class Engine:
    def __init__(self, state_dir: Path, journal: Journal, catalog: Catalog, raw_dir: Path | None = None,
                 seed_dir: Path | None = None, max_live: int = 8, now=clock.utcnow, refresh=None):
        self.dir, self.journal, self.catalog = Path(state_dir), journal, catalog
        self.raw_dir, self.seed_dir, self.max_live = Path(raw_dir or sources.RAW), seed_dir, max_live
        self.now = now
        self._refresh = refresh or (lambda only: sources.refresh(self.raw_dir, only=only))
        self._lock = threading.Lock()       # un seul cycle à la fois
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._models: dict[str, tuple[tuple, object]] = {}
        self.panel: pd.DataFrame | None = None
        self.running = False
        self.next_run_at: str | None = None
        self.state: dict = {"generated_at": None, "sources": {}, "forecast": None, "problem": None, "last_full_at": None}
        self._load()

    # ---------- état persistant ----------
    @property
    def panel_path(self) -> Path:
        return self.dir / "panel.pkl"

    def _load(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            self.state.update(json.loads((self.dir / "state.json").read_text(encoding="utf-8")))
            if isinstance(self.state["problem"], str):   # état écrit par une version plus ancienne
                self.state["problem"] = {"code": "unknown"}
            self.panel = pd.read_pickle(self.panel_path)
        except FileNotFoundError:
            pass
        except Exception as exc:
            log.warning("dernier état illisible, il sera reconstruit : %s", type(exc).__name__)

    def _publish(self, **changes) -> None:
        state = clean({**self.state, **changes})
        self.state = state  # remplacement en une affectation : un lecteur voit l'ancien ou le nouveau, jamais un mélange
        write_atomic(self.dir / "state.json", json.dumps(state, ensure_ascii=False, allow_nan=False).encode())

    def _seed(self) -> None:
        if self.seed_dir and Path(self.seed_dir).resolve() != self.raw_dir.resolve() and Path(self.seed_dir).is_dir():
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            for n in sources.SOURCES:
                src, dst = Path(self.seed_dir) / f"{n}.csv", self.raw_dir / f"{n}.csv"
                if src.exists() and not dst.exists():
                    tmp = dst.with_suffix(".seed")
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dst)

    # ---------- fil d'arrière-plan ----------
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="sofr-refresh", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _loop(self) -> None:
        try:
            self._seed()
            if self.state["forecast"] is None:
                self.cycle(fetch=False)   # affiche l'instantané livré pendant le premier appel aux API
        except Exception:
            log.exception("préparation du premier état")
        while not self._stop.is_set():
            try:
                self.cycle()
            except Exception:
                log.exception("cycle interrompu, nouvel essai plus tard")
            f = self.state["forecast"] or {}
            failed = any(not s.get("ok") for s in self.state["sources"].values())
            delay = clock.next_delay(self.now(), f.get("target_date"), f.get("rrp_received", False), f.get("srf_received", False), failed)
            self.next_run_at = clock.iso(self.now() + timedelta(seconds=delay))
            self._stop.wait(delay)

    def plan(self) -> list[str] | None:
        """Sources à interroger maintenant : toutes le matin puis toutes les 3 h, sinon seulement celles qu'on attend."""
        f, now, last = self.state["forecast"], self.now(), self.state.get("last_full_at")
        if not f or not last:
            return None
        last = datetime.fromisoformat(last)
        pub = clock.publication(f["target_date"])
        if now - last >= FULL_EVERY or last < pub <= now:
            return None
        want = {n for n, s in self.state["sources"].items() if not s.get("ok") or s.get("partial")}
        want.add("nyfed_rates" if now >= pub else "nyfed_repo_ops")
        if f["rates_partial"]:
            want.add("nyfed_rates")
        return [n for n in sources.SOURCES if n in want]

    # ---------- un cycle ----------
    def cycle(self, fetch: bool = True) -> bool:
        """fetch=False : recalcul sur le cache, sans rien inscrire au journal."""
        if not self._lock.acquire(blocking=False):
            return False
        self.running = True
        try:
            status = {}
            if fetch:
                only = self.plan()
                if only is None:
                    self.state = {**self.state, "last_full_at": clock.iso(self.now())}
                try:
                    status = self._refresh(only)
                except Exception as exc:
                    log.warning("actualisation impossible : %s", type(exc).__name__)
                    status = {n: {"ok": False, "error": type(exc).__name__, "checked_at": clock.iso(self.now())} for n in only or sources.SOURCES}
            raw = self._read_raw()
            self._publish(sources=self._sources(status, raw))
            missing = [n for n in sources.SOURCES if n not in raw and n not in ("nyfed_soma", "treasurydirect_recent")]
            if missing:
                self._publish(problem={"code": "missing_sources", "sources": missing})
                return True
            try:
                panel = build_panel(raw, live=True)
                assert np.isfinite(panel[ANCHOR].iloc[-1])
            except Exception as exc:
                log.exception("construction du panel")
                self._publish(problem={"code": "bad_data", "error": type(exc).__name__})
                return True
            self.panel = panel
            write_atomic(self.panel_path, _pickle(panel))
            if fetch:
                self.journal.settle(self.now(), panel[TARGET])
            self._forecast(panel, raw, fetch)
            return True
        finally:
            self.running = False
            self._lock.release()

    def _read_raw(self) -> dict[str, pd.DataFrame]:
        out = {}
        for n in sources.SOURCES:
            try:
                out[n] = pd.read_csv(self.raw_dir / f"{n}.csv", low_memory=False)
            except FileNotFoundError:
                continue
            except Exception as exc:
                log.warning("cache %s illisible : %s", n, type(exc).__name__)
        return out

    def _sources(self, status: dict, raw: dict) -> dict:
        out = {}
        for n, (_, _, dcol, _) in sources.SOURCES.items():
            old, new = self.state["sources"].get(n, {}), status.get(n)
            s = {**old, "ok": old.get("ok"), "rows": len(raw[n]) if n in raw else 0}
            if new:
                s |= {"ok": bool(new.get("ok")), "error": new.get("error"), "checked_at": new.get("checked_at"), "partial": new.get("partial") or None}
                if s["ok"]:
                    s["last_ok_at"] = new.get("checked_at")
            col = DATE_COLS.get(n, dcol)
            s["last"] = None
            if n in raw and col in raw[n]:
                d = raw[n][col].dropna().astype(str).str[:10]
                d = d[d <= self._today()]   # TreasuryDirect liste aussi des annonces à venir
                s["last"] = d.max() if len(d) else None
            out[n] = s
        return out

    def _today(self) -> str:
        return str(self.now().astimezone(clock.NY).date())

    def _degraded(self, raw: dict) -> list[dict]:
        """Données trop anciennes ou trouées. Sans annonces récentes du Trésor, les règlements tomberaient à 0 sans bruit."""
        today, out = self._today(), []
        age = lambda d: int(np.busday_count(d, today, holidays=BDAY.holidays)) if d <= today else 0
        for n, limit in DEGRADED_AFTER.items():
            last = self.state["sources"][n].get("last")
            if last and age(last) > limit:
                out.append({"key": n, "since": last})
        d = pd.concat([raw[n]["announcemt_date"] for n in ("treasury_auctions", "treasurydirect_recent") if n in raw])
        d = np.unique(d.dropna().astype(str).str[:10].to_numpy(dtype=str))
        d = d[(d <= today) & (d >= str((pd.Timestamp(today) - pd.Timedelta(days=400)).date()))]
        if not len(d) or age(str(d[-1])) > ISSUANCE_MAX_AGE:
            out.append({"key": "issuance", "since": str(d[-1]) if len(d) else None})
        else:
            gap = np.busday_count(d[:-1].astype("datetime64[D]"), d[1:].astype("datetime64[D]"), holidays=BDAY.holidays)
            if len(gap) and gap.max() > ISSUANCE_MAX_GAP:
                k = int(np.flatnonzero(gap > ISSUANCE_MAX_GAP)[-1])
                out.append({"key": "issuance_gap", "since": str(d[k]), "until": str(d[k + 1])})
        return out

    def _forecast(self, panel: pd.DataFrame, raw: dict, journalize: bool) -> None:
        known = panel[panel[TARGET].notna() & panel[ANCHOR].notna()]
        row = panel.iloc[-1:].copy()
        row[HIDDEN] = np.nan
        J, D = panel.index[-1], known.index[-1]
        ops = raw["nyfed_repo_ops"]
        day = ops[ops["op"].astype(str).str[:10] == str(J.date())]
        afternoon = day["close"].astype(str).str[:5] >= "12:00"
        # La recherche de l'API peut lister une opération avant ses résultats : seul un montant renseigné compte.
        done = pd.to_numeric(day["accepted"], errors="coerce").notna() & day["upd"].notna()
        is_rrp = day["type"].eq("Reverse Repo") & day["term"].eq("Overnight")
        fred = raw["fred"]
        pol = {k: fred[fred["id"].eq(k)].sort_values("date").iloc[-1] for k in ("IORB", "DFEDTARL", "DFEDTARU")}
        seen = pd.Timestamp(pol["IORB"]["date"])
        # Décision postérieure au dernier IORB connu de FRED : le panel la lit alors dans le taux de la facilité repo de la Fed.
        pending = FOMC[(FOMC >= seen) & (FOMC < J)]
        rated = ops["type"].eq("Repo") & ops["term"].eq("Overnight") & ops["details"].astype(str).str.contains(r"Treasury:[^:]*:[\d.]+")
        when = ops.loc[rated, "op"].astype(str).str[:10]
        caught = bool(len(pending) and ((when > str(pending[-1].date())) & (when <= str(J.date()))).any() and (when <= str(seen.date())).any())
        fc = {"target_date": str(J.date()), "prev_date": str(D.date()), "prev": float(known[TARGET].iloc[-1]),
              "anchor": round(float(row[ANCHOR].iloc[0]), 6), "iorb": float(row["iorb_level"].iloc[0]),
              "target_lo": float(pol["DFEDTARL"]["value"]), "target_hi": float(pol["DFEDTARU"]["value"]),
              "rrp_received": bool((is_rrp & done).any()), "srf_received": bool((day["type"].eq("Repo") & afternoon & done).any()),
              "rrp_bn": _num(row["rrp_bn"].iloc[0]), "d_iorb_bp": round(float(row["d_iorb"].iloc[0]), 3),
              "policy_stale": bool(len(pending)) and not caught, "policy_from_repo": caught, "degraded": self._degraded(raw),
              "rates_partial": [s.upper() for s, g in raw["nyfed_rates"].groupby("series") if str(g["date"].max())[:10] < str(D.date())],
              "methods": [], "computing": True}
        key = (str(D.date()), tuple(known[TARGET].tail(10).round(4)))
        reg = registry()
        info = {m["name"]: m for m in self.catalog.methods()}
        names = [n for n in self.catalog.live_names(self.max_live) if n in reg]
        self._models = {n: v for n, v in self._models.items() if n in names}
        prior = self.state["forecast"]
        fresh_target = not prior or prior["target_date"] != fc["target_date"]
        for n in names:
            fc["methods"].append({"name": n, "label": info[n]["label"], "family": info[n]["family"], "reference": info[n]["reference"],
                                  "champion": info[n]["champion"], "incomplete": blind(fc) and not info[n]["reference"], **self._run(n, reg[n], key, known, row, fc)})
            if fresh_target:  # premier calcul pour cette date : on affiche chaque méthode dès qu'elle est prête
                self._publish(forecast=dict(fc, headline=self._headline(fc)), generated_at=clock.iso(self.now()), problem=None)
        fc["computing"] = False
        # Règlements du Trésor inconnus : les modèles les croient nuls. Ni sens, ni signal, ni explication.
        fc["direction"] = None if blind(fc) else insight.direction_block(fc, self.catalog.selection())
        fc["explanations"] = [] if blind(fc) else insight.explain(self._models, fc, panel, known, row)
        fc["headline"] = self._headline(fc)
        self._publish(forecast=fc, generated_at=clock.iso(self.now()), problem=None)
        # Tant que la Fed de New York n'a jamais répondu à ce serveur, on n'a que l'instantané livré : rien au journal.
        if journalize and self.state["sources"]["nyfed_rates"].get("last_ok_at"):
            now = self.now()  # relu ici : un calcul long peut finir après la publication
            st = clock.status(now, fc["target_date"], fc["rrp_received"], fc["srf_received"])
            self.journal.issue(now, fc, st["stage"], (fc["headline"] or {}).get("name"), insight.signal_rule(self.catalog.selection()))

    def _run(self, name: str, cls: type, key: tuple, known: pd.DataFrame, row: pd.DataFrame, fc: dict) -> dict:
        try:
            t0 = time.monotonic()
            cached = self._models.get(name)
            if cached and cached[0] == key:
                model = cached[1]
            else:
                model = cls()
                model.fit(known.copy())
                self._models[name] = (key, model)
            q = model.predict(row.copy(), known.copy()).reindex(row.index).iloc[0]
            bp = float(q["pred_bp"])
            if not np.isfinite(bp) or abs(bp) > 500:
                raise ValueError("prévision hors limites")
            lo, hi = _num(q.get("lo_bp")), _num(q.get("hi_bp"))
            if lo is None or hi is None:
                lo = hi = None
            pred = round(fc["anchor"] + bp / 100, 5)
            change = round((pred - fc["prev"]) * 100, 3)
            return {**insight.probabilities(model, q, row, known, fc), "pred": pred, "change_bp": change, "direction": int(direction(np.array([change]))[0]),
                    "lo": None if lo is None else round(fc["anchor"] + min(lo, hi) / 100, 5),
                    "hi": None if hi is None else round(fc["anchor"] + max(lo, hi) / 100, 5), "seconds": round(time.monotonic() - t0, 2)}
        except Exception as exc:
            log.exception("méthode %s", name)
            self._models.pop(name, None)
            return {"pred": None, "lo": None, "hi": None, "change_bp": None, "direction": None, "error": type(exc).__name__}

    def _headline(self, fc: dict) -> dict | None:
        """Champion s'il a tourné, sinon la suivante dans l'ordre de priorité, et on dit pourquoi."""
        ok = [m for m in fc["methods"] if m["pred"] is not None]
        if not ok:
            return None
        if blind(fc):
            refs = sorted((m for m in ok if m["reference"]), key=lambda m: m["name"] != REFERENCE)
            return {"name": refs[0]["name"], "reason": "treasury_missing"} if refs else None
        champion = (self.catalog.selection() or {}).get("champion")
        first = ok[0]
        why = ("champion" if first["name"] == champion else "champion_unavailable" if champion else
               "reference" if first["reference"] else "best_valid")
        return {"name": first["name"], "reason": why}

    # ---------- lectures pour l'API ----------
    def snapshot(self) -> dict:
        s, now = self.state, self.now()
        f = s["forecast"]
        return {"now": clock.iso(now), "generated_at": s["generated_at"], "problem": s["problem"], "refreshing": self.running,
                "next_refresh_at": self.next_run_at, "forecast": f,
                "status": clock.status(now, f["target_date"], f["rrp_received"], f["srf_received"]) if f else None}

    def source_list(self) -> list[dict]:
        now = self.now()
        today, out = pd.Timestamp(now.astimezone(clock.NY).date()), []
        for n in sources.SOURCES:
            s = self.state["sources"].get(n, {})
            late = None
            if s.get("last"):
                late = int(np.busday_count(s["last"], str(today.date()), holidays=BDAY.holidays)) if s["last"] <= str(today.date()) else 0
            fresh = "late" if late is not None and late > NORMAL_AGE.get(n, 5) else "ok"
            level = ("missing" if not s.get("rows") else "down" if s.get("ok") is False else "unchecked" if not s.get("checked_at")
                     else "partial" if s.get("partial") else fresh)
            out.append({"name": n, "level": level, "shown": fresh if level == "down" else level, "business_days_old": late,
                        **{k: s.get(k) for k in ("ok", "error", "rows", "last", "checked_at", "last_ok_at", "partial")}})
        return out

    def history(self, days: int | None, method: str | None) -> dict:
        p = self.panel
        if p is None:
            return {"date": [], "sofr": [], "iorb": []}
        h = p.loc[p[TARGET].notna(), [TARGET, "iorb_level"]]
        h = h.tail(days) if days else h
        out = {"date": [str(d.date()) for d in h.index], "sofr": h[TARGET].tolist(), "iorb": h["iorb_level"].tolist()}
        if method:
            r = self.catalog.replay(method)
            if r is not None:
                r = r.reindex(h.index)
                out["replay"] = {c: r[c].tolist() for c in ("pred", "lo", "hi")}
            j = self.journal.frame()
            j = j[j["method"].eq(method)].sort_values("id").drop_duplicates("target_date", keep="last").set_index("target_date")
            out["issued"] = {c: j[c].reindex(out["date"]).tolist() for c in ("pred", "lo", "hi", "stage")}
            out["issued"]["stage"] = [x if isinstance(x, str) else None for x in out["issued"]["stage"]]
        return clean(out)

    def variables(self) -> list[dict]:
        """Valeur du jour de chaque variable et sa position dans l'historique récent."""
        if self.panel is None:
            return []
        p, out = self.panel, []
        for g, cols in FEATURE_GROUPS.items():
            items = []
            for c in cols:
                v, past = _num(p[c].iloc[-1]), p[c].iloc[-253:-1].dropna()
                items.append({"name": c, "value": v, "previous": _num(p[c].iloc[-2]) if len(p) > 1 else None,
                              "percentile": round(100 * float((past <= v).mean()), 1) if v is not None and len(past) > 60 and past.nunique() > 2 else None})
            out.append({"group": g, "items": items})
        return clean(out)


def blind(fc: dict) -> bool:
    """Vrai si les règlements du Trésor manquent ou sont périmés : seule une référence, qui ne les utilise pas, reste fiable."""
    return any(d["key"].startswith("issuance") for d in fc["degraded"])


def _num(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _pickle(df: pd.DataFrame) -> bytes:
    import pickle

    return pickle.dumps(df, protocol=5)


