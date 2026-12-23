"""Journal prospectif : seules des prévisions émises AVANT la publication y entrent, et elles n'en bougent plus.

La base elle-même refuse une prévision tardive, une modification ou une suppression.
Une prévision rejouée sur le passé n'a aucun chemin pour entrer ici.
"""
from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sofr_lab.calendar import BDAY
from sofr_lab.evaluation import direction

from .clock import iso, publication
from .insight import is_strong

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
  id INTEGER PRIMARY KEY, target_date TEXT NOT NULL, method TEXT NOT NULL, label TEXT NOT NULL,
  stage TEXT NOT NULL CHECK (stage IN ('preliminary', 'final')),
  issued_at TEXT NOT NULL, publication_at TEXT NOT NULL, data_through TEXT NOT NULL,
  prev REAL NOT NULL, anchor REAL NOT NULL, pred REAL NOT NULL, lo REAL, hi REAL, headline INTEGER NOT NULL DEFAULT 0,
  UNIQUE (target_date, method, stage), CHECK (issued_at < publication_at));
CREATE TABLE IF NOT EXISTS fixings (
  target_date TEXT PRIMARY KEY, rate REAL NOT NULL, received_at TEXT NOT NULL, revised REAL);
CREATE TRIGGER IF NOT EXISTS forecasts_no_update BEFORE UPDATE ON forecasts
  BEGIN SELECT RAISE(ABORT, 'une prévision émise est figée'); END;
CREATE TRIGGER IF NOT EXISTS forecasts_no_delete BEFORE DELETE ON forecasts
  BEGIN SELECT RAISE(ABORT, 'une prévision émise est figée'); END;
CREATE TRIGGER IF NOT EXISTS forecasts_before_fixing BEFORE INSERT ON forecasts
  WHEN EXISTS (SELECT 1 FROM fixings WHERE target_date = NEW.target_date)
  BEGIN SELECT RAISE(ABORT, 'le fixing est déjà connu'); END;
"""


# Colonnes ajoutées après la première version : la base existante est complétée, ses lignes ne changent pas.
ADDED = {"p_down": "REAL", "p_stable": "REAL", "p_up": "REAL", "d_iorb_bp": "REAL",
         "signal_threshold": "REAL", "signal": "INTEGER", "degraded": "TEXT"}  # signal : 1 fort, 0 non, NULL si aucune règle ce jour-là ; degraded : données manquantes à l'émission


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._db()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            have = {c[1] for c in db.execute("PRAGMA table_info(forecasts)")}
            for name, kind in ADDED.items():
                if name not in have:
                    db.execute(f"ALTER TABLE forecasts ADD COLUMN {name} {kind}")
            db.commit()

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def issue(self, now: datetime, forecast: dict, stage: str, headline: str | None, rule: dict | None = None) -> int:
        """Fige les prévisions du moment. La première de chaque étape fait foi ; les suivantes sont ignorées."""
        target, pub = forecast["target_date"], publication(forecast["target_date"])
        if now >= pub:
            return 0
        move = forecast.get("d_iorb_bp", 0.0)
        holes = ",".join(x["key"] for x in forecast.get("degraded") or []) or None

        def sense(m: dict) -> tuple:
            p = m.get("proba")
            if not p:
                return None, None, None, move, None, None
            mine = rule if rule and rule["method"] == m["name"] else None
            return (p["down"], p["stable"], p["up"], move, mine and mine["threshold"],
                    None if mine is None else int(is_strong(p, mine, move) and not forecast.get("policy_stale") and not holes))
        rows = [(target, m["name"], m["label"], stage, iso(now), iso(pub), forecast["prev_date"], forecast["prev"],
                 forecast["anchor"], m["pred"], m["lo"], m["hi"], int(m["name"] == headline), *sense(m), holes)
                for m in forecast["methods"] if m.get("pred") is not None]
        with closing(self._db()) as db, db:
            if db.execute("SELECT 1 FROM fixings WHERE target_date = ?", (target,)).fetchone():
                return 0
            before = db.total_changes
            db.executemany("INSERT OR IGNORE INTO forecasts (target_date, method, label, stage, issued_at, publication_at,"
                           " data_through, prev, anchor, pred, lo, hi, headline, p_down, p_stable, p_up, d_iorb_bp, signal_threshold, signal, degraded)"
                           " VALUES (" + ",".join("?" * 20) + ")", rows)
            return db.total_changes - before

    def settle(self, now: datetime, sofr: pd.Series) -> int:
        """Rapproche les prévisions en attente des fixings publiés. Une révision est notée sans effacer la valeur initiale."""
        known = {str(d.date()): float(v) for d, v in sofr.dropna().items()}
        done = 0
        with closing(self._db()) as db, db:
            for r in db.execute("SELECT DISTINCT f.target_date d, x.rate, x.revised FROM forecasts f LEFT JOIN fixings x"
                                " ON x.target_date = f.target_date").fetchall():
                v = known.get(r["d"])
                if v is None:
                    continue
                if r["rate"] is None:
                    db.execute("INSERT INTO fixings (target_date, rate, received_at) VALUES (?,?,?)", (r["d"], v, iso(now)))
                    done += 1
                elif abs(v - (r["revised"] if r["revised"] is not None else r["rate"])) > 1e-9:
                    db.execute("UPDATE fixings SET revised = ? WHERE target_date = ?", (v, r["d"]))
        return done

    def frame(self) -> pd.DataFrame:
        with closing(self._db()) as db:
            rows = db.execute("SELECT f.*, x.rate actual, x.received_at, x.revised FROM forecasts f LEFT JOIN fixings x"
                              " ON x.target_date = f.target_date ORDER BY f.target_date, f.id").fetchall()
            cols = [c[1] for c in db.execute("PRAGMA table_info(forecasts)")] + ["actual", "received_at", "revised"]
        f = pd.DataFrame([tuple(r) for r in rows], columns=cols)
        for c in ("pred", "lo", "hi", "prev", "anchor", "actual", "revised", *(c for c in ADDED if c != "degraded")):
            f[c] = f[c].astype(float)
        f["error_bp"] = ((f["pred"] - f["actual"]) * 100).round(4)
        f["anchor_error_bp"] = ((f["anchor"] - f["actual"]) * 100).round(4)
        # Sens annoncé (issue la plus probable) et sens réel, par rapport au dernier fixing connu à l'émission.
        P = f[["p_down", "p_stable", "p_up"]].to_numpy(float)
        has = np.isfinite(P).all(axis=1)
        f["sense"] = np.where(has, np.nan_to_num(P).argmax(axis=1) - 1, np.nan) if len(f) else np.nan
        f["actual_sense"] = np.where(f["actual"].notna(), direction((f["actual"] - f["prev"]) * 100), np.nan) if len(f) else np.nan
        return f

    @staticmethod
    def _senses(done: pd.DataFrame) -> list[dict]:
        """Probabilités jugées sur les fixings publiés, jours de changement de l'IORB exclus : le sens y est connu d'avance."""
        out, d = [], done[done["sense"].notna() & done["d_iorb_bp"].fillna(0).eq(0)]
        for (name, stage), g in d.groupby(["method", "stage"], sort=False):
            P, y = g[["p_down", "p_stable", "p_up"]].to_numpy(float), g["actual_sense"].to_numpy(int) + 1
            hit, strong = g["sense"].to_numpy() == g["actual_sense"].to_numpy(), g["signal"].eq(1).to_numpy()
            out.append({"name": name, "label": g["label"].iloc[-1], "stage": stage, "n": len(g), "hit_rate": float(100 * hit.mean()),
                        "announced": float(100 * P.max(axis=1).mean()), "stable_share": float(100 * np.mean(y == 1)),
                        "brier": float(((P - np.eye(3)[y]) ** 2).sum(axis=1).mean()),
                        "signals": int(strong.sum()), "signal_hits": int(hit[strong].sum()), "has_rule": bool(g["signal"].notna().any())})
        return out

    def report(self, method: str | None = None, limit: int = 250) -> dict:
        f = self.frame()
        out = {"started_at": f["issued_at"].min() if len(f) else None, "issued": len(f), "targets": int(f["target_date"].nunique()),
               "scores": [], "senses": [], "rows": [], "missed": [], "methods": []}
        if f.empty:
            return out
        out["methods"] = [{"name": n, "label": g["label"].iloc[-1]} for n, g in f.groupby("method", sort=False)]
        done = f[f["actual"].notna()]
        heads = done[done["headline"].eq(1)].assign(method="__headline__", label="Prévision affichée à l'accueil")
        for (name, stage), g in pd.concat([heads, done]).groupby(["method", "stage"], sort=False):
            e, a = g["error_bp"].abs(), g["anchor_error_bp"].abs()
            band = g[g["lo"].notna() & g["hi"].notna()]
            out["scores"].append({
                "name": name, "label": g["label"].iloc[-1], "stage": stage, "n": len(g), "mae": float(e.mean()),
                "mae_reference": float(a.mean()), "within_1bp": float(100 * np.mean(e <= 1 + 1e-9)),
                "cover80": float(100 * np.mean((band["actual"] >= band["lo"] - 1e-9) & (band["actual"] <= band["hi"] + 1e-9)))
                if len(band) else None})
        out["senses"] = self._senses(done)
        shown = f[f["method"].eq(method)] if method else f[f["headline"].eq(1)]
        shown = shown.sort_values(["target_date", "id"], ascending=False).head(limit)
        keep = ["target_date", "method", "label", "stage", "issued_at", "publication_at", "prev", "pred", "lo", "hi", "actual",
                "revised", "received_at", "error_bp", "anchor_error_bp", "p_down", "p_stable", "p_up", "signal", "d_iorb_bp", "sense", "actual_sense", "degraded"]
        out["rows"] = shown[keep].astype(object).where(shown[keep].notna(), None).to_dict("records")
        span = pd.date_range(f["target_date"].min(), f["target_date"].max(), freq=BDAY)
        out["missed"] = sorted({str(d.date()) for d in span} - set(f["target_date"]), reverse=True)[:limit]
        return out

    def csv(self) -> str:
        buf = io.StringIO()
        self.frame().drop(columns="id").to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
        return buf.getvalue()
