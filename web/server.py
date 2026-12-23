"""API et site. Lancement : uvicorn web.server:app (un seul processus : le fil d'actualisation vit dedans)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import logging
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import settings  # avant sofr_lab : charge .env
from sofr_lab.evaluation import WINDOWS
from sofr_lab.panel import FEATURE_GROUPS

from . import workshop
from .catalog import REFERENCE, Catalog, clean
from .engine import Engine
from .journal import Journal

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s : %(message)s")


class _HideKey(logging.Filter):
    """La clé FRED figure dans l'URL des erreurs de requests : on la retire des journaux."""

    def filter(self, record):
        key = os.getenv("FRED_API_KEY")
        if key and key in (msg := record.getMessage()):
            record.msg, record.args = msg.replace(key, "***"), ()
        return True


for _h in logging.getLogger().handlers:
    _h.addFilter(_HideKey())

log = logging.getLogger("web.server")
STATIC = Path(__file__).parent / "static"


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    groups: list[str] = Field(min_length=1, max_length=len(FEATURE_GROUPS))
    model: Literal["ridge", "huber", "trees"] = "ridge"
    regularisation: Literal["faible", "moyenne", "forte"] = "moyenne"
    years: Literal[0, 2, 4] = 0

    @field_validator("groups")
    @classmethod
    def known(cls, v):
        if unknown := set(v) - set(FEATURE_GROUPS):
            raise ValueError(f"groupes inconnus : {', '.join(sorted(unknown))[:100]}")
        return list(dict.fromkeys(v))


def create_app(engine: Engine | None = None, auto: bool | None = None) -> FastAPI:
    auto = settings.AUTO_REFRESH if auto is None else auto
    if engine is None:
        engine = Engine(settings.STATE_DIR, Journal(settings.JOURNAL_DB), Catalog(), raw_dir=settings.RAW_DIR, seed_dir=settings.SEED_DIR, max_live=settings.MAX_LIVE)

    @asynccontextmanager
    async def lifespan(_):
        if auto:
            engine.start()
        yield
        engine.stop()

    app = FastAPI(title="SOFR Lab", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.engine = engine
    training = threading.Lock()

    @app.middleware("http")
    async def headers(request: Request, call_next):
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["Content-Security-Policy"] = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                                "object-src 'none'; base-uri 'none'; form-action 'self'")
        r.headers["Cache-Control"] = ("public, max-age=31536000, immutable" if request.url.path.startswith("/static/fonts/")
                                      else "no-store" if request.url.path.startswith("/api/") else "no-cache")
        return r

    def forecast() -> dict:
        s = engine.snapshot()
        f = s["forecast"]
        if f:
            s["headline"] = next((dict(m, reason=f["headline"]["reason"]) for m in f["methods"] if f["headline"] and m["name"] == f["headline"]["name"]), None)
        return s

    @app.get("/api/forecast")
    def api_forecast():
        return forecast()

    @app.get("/api/state")
    def api_state():
        """Tout ce qu'il faut pour l'accueil, en un appel."""
        sel = engine.catalog.selection()
        j = engine.journal.report(limit=5)
        return {**forecast(), "sources": engine.source_list(),
                "selection": sel and {k: sel.get(k) for k in ("champion", "retained", "summary_fr", "summary_en", "generated_at")},
                "journal": {k: j[k] for k in ("started_at", "targets", "scores", "senses", "rows")}}

    @app.get("/api/methods")
    def api_methods():
        sel = engine.catalog.selection()
        live = {m["name"]: m for m in ((engine.state["forecast"] or {}).get("methods") or [])}
        return clean({"methods": [dict(m, live=live.get(m["name"])) for m in engine.catalog.methods()], "windows": WINDOWS, "reference": REFERENCE,
                      "selection": sel and {k: sel.get(k) for k in ("champion", "retained", "summary_fr", "summary_en", "generated_at")}})

    @app.get("/api/methods/{name}")
    def api_method(name: str):
        d = engine.catalog.detail(name)
        if d is None:
            raise HTTPException(404, {"code": "method_unknown"})
        d["live"] = next((m for m in ((engine.state["forecast"] or {}).get("methods") or []) if m["name"] == name), None)
        d["windows"] = WINDOWS
        return d

    @app.get("/api/notebooks/{file}")
    def api_notebook(file: str):
        known = {p.name: p for p in engine.catalog.notebooks.glob("*.ipynb")}   # liste fermée : aucun chemin ne vient du visiteur
        if file not in known:
            raise HTTPException(404, {"code": "notebook_unknown"})
        return FileResponse(known[file], media_type="application/x-ipynb+json", filename=file)

    @app.get("/api/history")
    def api_history(days: int | None = Query(None, ge=5, le=5000), method: str | None = Query(None, max_length=80)):
        return engine.history(days, method)

    @app.get("/api/journal")
    def api_journal(method: str | None = Query(None, max_length=80)):
        return clean(engine.journal.report(method))

    @app.get("/api/journal.csv", response_class=PlainTextResponse)
    def api_journal_csv():
        return PlainTextResponse(engine.journal.csv(), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": 'attachment; filename="journal-sofr-lab.csv"'})

    @app.get("/api/sources")
    def api_sources():
        s = engine.snapshot()
        return {"now": s["now"], "refreshing": s["refreshing"], "next_refresh_at": s["next_refresh_at"], "sources": engine.source_list(),
                "variables": engine.variables(), "target_date": (s["forecast"] or {}).get("target_date")}

    @app.get("/api/health")
    def api_health():
        """503 seulement si le site ne peut plus se mettre à jour seul ; une API en panne ne justifie pas un redémarrage."""
        ok = engine.alive or not auto
        s = engine.snapshot()
        return JSONResponse({"ok": ok, "now": s["now"], "generated_at": s["generated_at"], "forecast_ready": bool(s["forecast"]),
                             "sources_down": [x["name"] for x in engine.source_list() if x["ok"] is False]}, 200 if ok else 503)

    @app.get("/api/workshop")
    def api_workshop():
        return {"groups": FEATURE_GROUPS, "models": workshop.MODELS, "regularisation": list(workshop.STRENGTH), "years": [0, 2, 4],
                "ready": engine.panel is not None, "timeout": settings.TRAIN_TIMEOUT}

    @app.post("/api/train")
    def api_train(cfg: TrainConfig):
        if engine.panel is None or not engine.panel_path.exists():
            raise HTTPException(503, {"code": "not_ready"})
        if not training.acquire(blocking=False):
            raise HTTPException(429, {"code": "busy"}, headers={"Retry-After": "10"})
        try:
            return {"config": cfg.model_dump(), **workshop.run(engine.panel_path, cfg.model_dump(), settings.TRAIN_TIMEOUT)}
        except subprocess.TimeoutExpired:
            raise HTTPException(504, {"code": "timeout", "seconds": settings.TRAIN_TIMEOUT}) from None
        except Exception:
            log.exception("atelier")
            raise HTTPException(500, {"code": "failed"}) from None
        finally:
            training.release()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def __getattr__(name: str):
    """`app` n'est créée qu'à la demande d'uvicorn : importer ce module n'ouvre ni journal ni dossier."""
    if name != "app":
        raise AttributeError(name)
    globals()["app"] = create_app()
    return globals()["app"]
