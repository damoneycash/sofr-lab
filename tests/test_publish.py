"""Publication sans serveur : rien ne se perd entre deux passages du robot. Aucun appel réseau."""
import json
import shutil

from test_web import lab  # noqa: F401  (banc d'essai partagé)
from web import publish
from web.catalog import Catalog
from web.engine import Engine
from web.journal import Journal


def passage(lab, state, site):
    e = Engine(state, Journal(state / "journal.sqlite3"), Catalog(lab.results), raw_dir=state / "raw", now=lambda: lab.world.now)
    return e, publish.run(e, site, state)


def test_journal_survives_fresh_machines_and_site_is_complete(lab, tmp_path):  # noqa: F811
    state, site = tmp_path / "a" / "state", tmp_path / "site"
    state.mkdir(parents=True)
    _, out = passage(lab, state, site)
    assert out["target_date"] == "2026-12-16" and out["problem"] is None
    first = (state / "journal.csv").read_text(encoding="utf-8")
    for k, when in enumerate(["2026-12-16 13:55", "2026-12-17 08:12"]):
        lab.world.set(when)
        new = tmp_path / f"machine{k}" / "state"     # nouvelle machine : seulement ce que Git garde
        shutil.copytree(state, new, ignore=shutil.ignore_patterns("panel.pkl", "*-wal", "*-shm"))
        state = new
        e, _ = passage(lab, state, site)
    assert not list(state.glob("*-wal"))
    j = e.journal.frame()
    old = j[j.target_date == "2026-12-16"]
    assert set(old.stage) == {"preliminary", "final"} and old.actual.notna().all()
    assert first.splitlines()[1].split(",")[1] in (state / "journal.csv").read_text(encoding="utf-8")

    html = (site / "index.html").read_text(encoding="utf-8")
    assert 'name="sofr-static"' in html and '="/' not in html       # doit marcher dans un sous-dossier
    assert json.loads((site / "api/state.json").read_text(encoding="utf-8"))["forecast"]["target_date"] == "2026-12-17"
    for f in ("api/journal.json", "api/sources.json", "api/history.json", "api/history/policy_anchor.json", "api/methods/policy_anchor.json",
              "api/journal/policy_anchor.json", "api/journal.csv", "api/workshop.json", "api/panel.json", "static/train.js", "static/app.js", "static/i18n/en.json"):
        assert (site / f).stat().st_size > 50, f


def test_api_failure_keeps_past_forecasts(lab, tmp_path):  # noqa: F811
    state = tmp_path / "state"
    state.mkdir()
    e, _ = passage(lab, state, tmp_path / "site")
    n = len(e.journal.frame())
    lab.world.down = set(e.state["sources"])
    lab.world.set("2026-12-16 11:00")
    e, out = passage(lab, state, tmp_path / "site")
    assert len(e.journal.frame()) == n > 0 and out["target_date"] == "2026-12-16"
