"""Méthodes connues du site : registre + results/*.json + results/selection.json. Aucun nom de méthode n'est écrit en dur."""
from __future__ import annotations

import importlib
import json
import logging
import pkgutil
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd

import sofr_lab.methods as pkg
from sofr_lab import evaluation
from sofr_lab.sources import ROOT

log = logging.getLogger("web.catalog")
REFERENCE = "policy_anchor"  # référence du protocole d'évaluation


def registry() -> dict[str, type]:
    """Registre officiel ; si un fichier de méthode est cassé, on garde les autres."""
    try:
        return pkg.registry()
    except Exception as exc:  # erreur autre qu'ImportError dans un module
        log.warning("registre incomplet : %s", exc)
    out = {}
    for m in pkgutil.iter_modules(pkg.__path__):
        try:
            mod = importlib.import_module(f"{pkg.__name__}.{m.name}")
            out.update({c.name: c for c in getattr(mod, "METHODS", [])})
        except Exception as exc:
            log.warning("méthode %s ignorée : %s", m.name, type(exc).__name__)
    return out


def clean(x):
    """JSON strict : NaN et infinis deviennent null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


class Catalog:
    def __init__(self, results: Path | None = None, notebooks: Path = ROOT / "notebooks"):
        self._results, self.notebooks = results, notebooks
        self._cache: dict[Path, tuple[float, object]] = {}
        self._lock = threading.Lock()

    @property
    def results(self) -> Path:
        return self._results or evaluation.RESULTS

    def _read(self, path: Path, parse):
        """Lecture avec cache sur la date de modification ; un fichier en cours d'écriture garde l'ancienne version."""
        with self._lock:
            old = self._cache.get(path)
            try:
                stamp = path.stat().st_mtime_ns
                if old and old[0] == stamp:
                    return old[1]
                value = parse(path)
            except FileNotFoundError:
                self._cache.pop(path, None)
                return None
            except Exception as exc:
                log.warning("lecture de %s impossible : %s", path.name, type(exc).__name__)
                return old[1] if old else None
            self._cache[path] = (stamp, value)
            return value

    def _json(self, path: Path):
        v = self._read(path, lambda p: clean(json.loads(p.read_text(encoding="utf-8"))))
        return v if isinstance(v, dict) else None

    def selection(self) -> dict | None:
        return self._json(self.results / "selection.json")

    def methods(self) -> list[dict]:
        """Toutes les méthodes, triées du meilleur au moins bon. Sans selection.json : par erreur sur la validation."""
        reg, sel = registry(), self.selection() or {}
        rank = {r["name"]: (i, r) for i, r in enumerate(sel.get("ranking") or []) if isinstance(r, dict) and r.get("name")}
        retained = set(sel.get("retained") or [])
        files = {p.stem for p in self.results.glob("*.json")} - {"selection"} if self.results.is_dir() else set()
        out = []
        for name in {*reg, *files}:
            res = self._json(self.results / f"{name}.json") or {}
            if name not in reg and not isinstance(res.get("metrics"), dict):
                continue  # fichier de résultats qui ne décrit pas une méthode
            cls, r = reg.get(name), rank.get(name, (None, {}))[1]
            fam = r.get("family") or res.get("family") or getattr(cls, "family", "autre")
            out.append({
                "name": name, "label": r.get("label") or res.get("label") or getattr(cls, "label", name), "family": fam,
                "description": res.get("description") or getattr(cls, "description", ""), "notes": res.get("notes") or "",
                "metrics": res.get("metrics") or {}, "data_through": res.get("data_through"), "available": cls is not None,
                "reference": fam == "référence", "champion": name == sel.get("champion"),
                "retained": name in retained or name == sel.get("champion"), "verdict": r.get("verdict"), "verdict_en": r.get("verdict_en"), "score": r.get("score"),
                "rank": rank[name][0] + 1 if name in rank else None})

        def key(m):
            mae = (m["metrics"].get("valid") or {}).get("mae")
            return (m["rank"] or 10 ** 6, mae if mae is not None else 10 ** 6, m["name"])
        return sorted(out, key=key)

    def live_names(self, limit: int) -> list[str]:
        """Méthodes recalculées en production, dans l'ordre de priorité d'affichage. Les références ferment la marche."""
        ms = [m for m in self.methods() if m["available"]]
        refs = sorted((m["name"] for m in ms if m["reference"]), key=lambda n: n != REFERENCE)
        if self.selection():
            order = [self.selection().get("champion"), *(self.selection().get("retained") or [])]
            chosen = [n for n in dict.fromkeys(order) if any(m["name"] == n for m in ms)]
        else:
            chosen = [m["name"] for m in ms if not m["reference"] and m["metrics"].get("valid")][:limit]
        return list(dict.fromkeys(chosen + refs))

    def notebook(self, name: str) -> str | None:
        """Notebook qui importe le module de la méthode. S'il y en a plusieurs, le plus spécifique (le moins de modules cités)."""
        cls = registry().get(name)
        if cls is None or not self.notebooks.is_dir():
            return None
        mod, found = cls.__module__.rsplit(".", 1)[-1], []

        def modules(p):
            t = p.read_text(encoding="utf-8")
            return frozenset(re.findall(r"sofr_lab\.methods\.(\w+)", t)) | {
                x for line in re.findall(r"sofr_lab\.methods import ([\w, ]+)", t) for x in re.split(r"[ ,]+", line)}
        for p in sorted(self.notebooks.glob("*.ipynb")):
            used = self._read(p, modules) or ()
            if mod in used:
                # Un notebook qui importe aussi un module d'aide (linear, baselines) reste celui de la méthode la moins partagée.
                found.append((len(used), p.name))
        return min(found)[1] if found else None

    def replay(self, name: str) -> pd.DataFrame | None:
        """Prévisions rejouées hors échantillon (results/<nom>.csv)."""
        if not name.replace("_", "").replace("-", "").isalnum():
            return None
        need = ["window", "actual", "prev", "anchor", "pred", "lo", "hi"]

        def parse(p):
            f = pd.read_csv(p, parse_dates=["date"], index_col="date").sort_index()
            return f[need][~f.index.duplicated(keep="last")]
        return self._read(self.results / f"{name}.csv", parse)

    def detail(self, name: str) -> dict | None:
        m = next((m for m in self.methods() if m["name"] == name), None)
        if m is None:
            return None
        m["notebook"] = self.notebook(name)
        f = self.replay(name)
        if f is not None and len(f):
            err, ref = (f["pred"] - f["actual"]) * 100, (f["anchor"] - f["actual"]) * 100
            m["replay"] = {"date": [str(d.date()) for d in f.index], "window": f["window"].tolist(),
                           "gain_cum_bp": (ref.abs() - err.abs()).cumsum().round(3).tolist(), "error_bp": err.round(3).tolist(),
                           "actual": f["actual"].tolist(), "pred": f["pred"].tolist(), "lo": f["lo"].tolist(), "hi": f["hi"].tolist(),
                           "reference_error_bp": ref.round(3).tolist()}
        return clean(m)
