"""Publication gratuite sans serveur : un passage du moteur, puis le site écrit en fichiers.

    python -m web.publish [dossier_du_site]

Lancé par .github/workflows/site.yml. L'état (journal, cache des API) vit dans `state/`, enregistré dans le dépôt
après chaque passage : rien n'est perdu entre deux passages, et l'historique Git date chaque prévision émise.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from . import settings, workshop  # avant sofr_lab : charge .env
from .catalog import Catalog
from .engine import Engine
from .journal import Journal

STATE = Path(os.getenv("SOFR_LAB_STATE") or settings.ROOT / "state")
HERE = Path(__file__).parent


def export(engine: Engine, site: Path) -> int:
    """Écrit toutes les réponses de l'API en fichiers, à côté des pages."""
    from fastapi.testclient import TestClient

    from .server import create_app

    tmp = site.with_name(site.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(HERE / "static", tmp / "static")
    html = (HERE / "static" / "index.html").read_text(encoding="utf-8")
    (tmp / "index.html").write_text(html.replace('<meta charset="utf-8">', '<meta charset="utf-8">\n<meta name="sofr-static" content="1">', 1), encoding="utf-8")
    (tmp / "static" / "index.html").unlink()
    client, n = TestClient(create_app(engine, auto=False)), 0

    def save(path: str, file: str) -> None:
        nonlocal n
        r = client.get("/api/" + path)
        r.raise_for_status()
        out = tmp / "api" / file
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        n += 1

    names = [m["name"] for m in client.get("/api/methods").json()["methods"]]
    for p in ("state", "methods", "journal", "sources", "history"):
        save(p, p + ".json")
    save("journal.csv", "journal.csv")
    for name in names:
        q = quote(name, safe="")
        save(f"methods/{q}", f"methods/{name}.json")
        save(f"history?method={q}", f"history/{name}.json")
        save(f"journal?method={q}", f"journal/{name}.json")
    save("workshop", "workshop.json")
    if engine.panel is not None:   # l'atelier s'entraîne dans le navigateur du visiteur
        (tmp / "api" / "panel.json").write_text(json.dumps(workshop.dataset(engine.panel), allow_nan=False, separators=(",", ":")), encoding="utf-8")
        n += 1
    for nb in engine.catalog.notebooks.glob("*.ipynb"):
        save("notebooks/" + quote(nb.name), "notebooks/" + nb.name)
    shutil.rmtree(site, ignore_errors=True)
    tmp.replace(site)
    return n


def close_journal(path: Path) -> None:
    """Un seul fichier, complet, prêt à être enregistré dans Git."""
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("PRAGMA journal_mode=DELETE")


def run(engine: Engine, site: Path, state: Path) -> dict:
    engine._seed()
    engine.cycle()
    n = export(engine, site)
    close_journal(engine.journal.path)
    (state / "journal.csv").write_text(engine.journal.csv(), encoding="utf-8", newline="")   # lisible directement sur GitHub
    f = engine.state["forecast"] or {}
    return {"target_date": f.get("target_date"), "headline": f.get("headline"), "problem": engine.state["problem"], "files": n,
            "sources": {k: v.get("ok") for k, v in engine.state["sources"].items()}}


def main() -> None:
    site = Path(sys.argv[1] if len(sys.argv) > 1 else settings.ROOT / "site").resolve()
    engine = Engine(STATE, Journal(STATE / "journal.sqlite3"), Catalog(), raw_dir=STATE / "raw", seed_dir=settings.SEED_DIR, max_live=settings.MAX_LIVE)
    out = run(engine, site, STATE)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if not out["target_date"]:
        sys.exit("Aucune prévision calculée : le site en ligne n'est pas remplacé.")


if __name__ == "__main__":
    main()
