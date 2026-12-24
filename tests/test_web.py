"""Site : cycle complet simulé à partir de l'instantané réel. Aucun appel réseau."""
import json
import re
import shutil
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sofr_lab import evaluation, sources
from sofr_lab.calendar import BDAY
from sofr_lab.methods.baselines import Persistence, PolicyAnchor
from web import catalog, clock, settings
from web.catalog import Catalog
from web.clock import NY
from web.engine import Engine
from web.journal import Journal
from web.server import create_app

pytestmark = pytest.mark.skipif(not (sources.ROOT / "data/raw/nyfed_rates.csv").exists(), reason="instantané absent")
SNAP = sources.load_raw(sources.ROOT / "data" / "raw")


def ny(s):
    return datetime.fromisoformat(s).replace(tzinfo=NY).astimezone(timezone.utc)


class World:
    """Les API telles qu'on les verrait à l'instant `now` ; `down` = sources en panne."""

    def __init__(self, now):
        self.now, self.down, self.calls, self.partial, self.hide = ny(now), set(), 0, {}, {}

    def set(self, now):
        self.now = ny(now)

    def visible(self, name):
        d, t = SNAP[name], self.now.astimezone(NY)
        today = pd.Timestamp(t.date())
        if name == "nyfed_rates":
            last = clock.expected_last_fixing(self.now)
            return d[pd.to_datetime(d["date"]) <= last]
        if name == "nyfed_repo_ops":
            return d[pd.to_datetime(d["upd"], errors="coerce") <= t.replace(tzinfo=None)]
        if name == "fred":
            policy = d["id"].isin(["IORB", "IOER", "DFEDTARU", "DFEDTARL"])
            limit = np.where(policy, today, today - BDAY)
            return d[pd.to_datetime(d["date"]).to_numpy() <= pd.to_datetime(limit).to_numpy()]
        if name == "treasury_tga":
            return d[pd.to_datetime(d["date"]) <= today - 2 * BDAY]
        if name == "nyfed_soma":
            return d[pd.to_datetime(d["asOfDate"]) < today]
        return d[pd.to_datetime(d["announcemt_date"], errors="coerce") < today]

    def install(self, monkeypatch):
        def fetcher(name, dcol):
            def fetch(start=None):
                self.calls += 1
                if name in self.down:
                    raise ConnectionError("API en panne")
                v = self.visible(name)
                if name in self.hide:
                    v = v[~self.hide[name](v)]
                v = v[v[dcol] >= start].copy() if start else v.copy()
                v.attrs["failed"] = self.partial.get(name, [])
                return v
            return fetch
        monkeypatch.setattr(sources, "SOURCES", {n: (fetcher(n, c), k, c, o) for n, (_, k, c, o) in sources.SOURCES.items()})

        def forbidden(*a, **k):
            raise AssertionError("appel réseau réel interdit dans les tests")
        monkeypatch.setattr(sources._session, "request", forbidden)


class Broken(evaluation.Method):
    name, label, family = "cassee", "Méthode cassée", "essai"

    def fit(self, train):
        raise RuntimeError("échec volontaire")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Banc d'essai : monde simulé, moteur et client HTTP isolés dans tmp_path."""
    class Lab:
        world = World("2026-12-16 10:00")
        results = tmp_path / "results"
        reg = {c.name: c for c in (Persistence, PolicyAnchor)}

        def engine(self, **kw):
            return Engine(tmp_path / "state", Journal(tmp_path / "state" / "j.sqlite3"), Catalog(self.results),
                          raw_dir=tmp_path / "raw", now=lambda: self.world.now, **kw)

        def add(self, *classes, valid_mae=1.0):
            for i, c in enumerate(classes):
                self.reg[c.name] = c
                src = json.loads((sources.ROOT / "results/policy_anchor.json").read_text(encoding="utf-8"))
                src |= {"name": c.name, "label": c.label, "family": c.family}
                src["metrics"]["valid"]["mae"] = valid_mae + i / 100
                (self.results / f"{c.name}.json").write_text(json.dumps(src), encoding="utf-8")
                shutil.copy(sources.ROOT / "results/policy_anchor.csv", self.results / f"{c.name}.csv")

        def select(self, champion, retained):
            (self.results / "selection.json").write_text(json.dumps({"champion": champion, "retained": retained, "ranking": [
                {"name": n, "label": n.title(), "family": "essai", "verdict": "retenue", "score": 1 / (i + 1)} for i, n in enumerate(retained)],
                "summary_fr": "Bilan.", "generated_at": "2026-12-22T10:00:00Z"}), encoding="utf-8")

        def client(self, engine):
            return TestClient(create_app(engine, auto=False))

    x = Lab()
    x.results.mkdir()
    for n in ("persistence", "policy_anchor"):
        for ext in ("csv", "json"):
            shutil.copy(sources.ROOT / "results" / f"{n}.{ext}", x.results)
    monkeypatch.setattr(catalog, "registry", lambda: dict(x.reg))
    monkeypatch.setattr("web.engine.registry", lambda: dict(x.reg))
    x.world.install(monkeypatch)
    return x


def make(n, bp=0.0, fam="essai"):
    class M(PolicyAnchor):
        name, label, family = n, f"Méthode {n}", fam

        def _bp(self, X):
            return pd.Series(bp, index=X.index)
    return M


# ---------- horloge ----------
@pytest.mark.parametrize("now,rrp,srf,stage,phase", [
    ("2026-12-22 08:05", False, False, "preliminary", "day"),
    ("2026-12-22 13:20", True, False, "preliminary", "day"),
    ("2026-12-22 13:50", True, True, "final", "day"),
    ("2026-12-22 14:40", True, False, "final", "day"),         # pas d'opération repo l'après-midi
    ("2026-12-22 15:00", False, False, "preliminary", "day"),  # ON RRP jamais reçu : on ne prétend pas au définitif
    ("2026-12-22 23:30", True, True, "final", "awaiting"),
    ("2026-12-23 07:59", True, True, "final", "awaiting"),
    ("2026-12-23 08:01", True, True, "final", "overdue"),
    ("2026-12-21 20:00", False, False, "preliminary", "early"),
])
def test_status_follows_new_york_time(now, rrp, srf, stage, phase):
    s = clock.status(ny(now), "2026-12-22", rrp, srf)
    assert (s["stage"], s["phase"]) == (stage, phase)


def test_holidays_and_time_zones():
    assert clock.publication("2026-12-24") == ny("2026-12-28 08:00")           # Noël est un vendredi
    assert clock.publication("2026-04-02") == ny("2026-04-06 08:00")           # Vendredi saint
    assert clock.publication("2026-06-10").hour == 8 and clock.iso(clock.publication("2026-06-10")).endswith("T12:00:00+00:00")
    assert clock.iso(clock.publication("2026-12-22")).endswith("T13:00:00+00:00")  # heure d'hiver
    assert str(clock.expected_last_fixing(ny("2026-12-28 07:00")).date()) == "2026-12-23"
    assert str(clock.expected_last_fixing(ny("2026-12-28 09:00")).date()) == "2026-12-24"
    # 1h du matin à Paris le 23 : encore le 22 à New York
    assert clock.status(datetime(2026, 12, 23, 0, 30, tzinfo=timezone.utc), "2026-12-22", True, True)["phase"] == "awaiting"
    assert clock.status(ny("2026-12-28 09:00"), "2026-12-22", True, True)["missing_fixings"] == 3


def test_schedule_is_tight_only_around_publications():
    d = lambda now, target, rrp=True, srf=True, bad=False: clock.next_delay(ny(now), target, rrp, srf, bad)
    assert d("2026-12-22 07:50", "2026-12-21") == 700                     # 8h00 + marge
    assert d("2026-12-22 08:03", "2026-12-21") == 300                     # fixing attendu, pas reçu
    assert d("2026-12-22 13:20", "2026-12-22", rrp=False, srf=False) == 300
    assert d("2026-12-22 10:00", "2026-12-22", rrp=False, srf=False) == 3600
    assert d("2026-12-26 10:00", "2026-12-24") == 3 * 3600                # samedi
    assert d("2026-12-26 10:00", "2026-12-24", bad=True) == 900


# ---------- cycle ----------
def test_full_day_then_publication(lab):
    e = lab.engine()
    assert e.cycle()
    f = e.state["forecast"]
    assert (f["target_date"], f["prev_date"], f["rrp_received"]) == ("2026-12-16", "2026-12-15", False)
    assert e.snapshot()["status"]["stage"] == "preliminary"
    lab.world.set("2026-12-16 13:20")
    e.cycle()
    assert e.state["forecast"]["rrp_received"] and e.snapshot()["status"]["stage"] == "preliminary"
    lab.world.set("2026-12-16 13:50")
    e.cycle()
    assert e.snapshot()["status"]["stage"] == "final"
    j = e.journal.frame()
    assert set(j["stage"]) == {"preliminary", "final"} and j["actual"].isna().all()
    assert (j[j.stage == "preliminary"].issued_at == clock.iso(ny("2026-12-16 10:00"))).all()  # la première fait foi

    lab.world.set("2026-12-17 08:02")
    e.cycle()
    f = e.state["forecast"]
    assert (f["target_date"], f["prev_date"]) == ("2026-12-17", "2026-12-16")
    j = e.journal.frame().query("target_date == '2026-12-16'")
    s = SNAP["nyfed_rates"]
    real = s[(s.series == "sofr") & (s.date == "2026-12-16")].rate.iloc[0]
    assert (j.actual == real).all() and len(j) == 4
    r = e.journal.report()
    assert {x["n"] for x in r["scores"]} == {1} and any(x["name"] == "__headline__" for x in r["scores"])


def test_no_forecast_is_journalled_after_publication(lab):
    e = lab.engine()
    e.cycle()
    lab.world.down = {"nyfed_rates"}
    lab.world.set("2026-12-17 08:30")
    e.cycle()
    assert e.snapshot()["status"]["phase"] == "overdue"
    assert set(e.journal.frame()["stage"]) == {"preliminary"}  # rien d'ajouté après 8h00


def test_calculation_finishing_after_publication_is_not_journalled(lab):
    class Slow(PolicyAnchor):
        name = "lente"

        def fit(self, train):
            lab.world.set("2026-12-16 08:01")
            return super().fit(train)
    lab.add(Slow)
    lab.world.set("2026-12-16 07:59")
    e = lab.engine()
    e.cycle()
    assert e.state["forecast"]["target_date"] == "2026-12-15" and e.journal.frame().empty


def test_database_refuses_late_or_altered_forecasts(lab):
    e = lab.engine()
    e.cycle()
    db = sqlite3.connect(e.journal.path)
    for q in ("UPDATE forecasts SET pred = 1", "DELETE FROM forecasts",
              "INSERT INTO forecasts (target_date, method, label, stage, issued_at, publication_at, data_through, prev, anchor, pred)"
              " SELECT target_date, 'x', label, stage, publication_at, publication_at, data_through, prev, anchor, pred FROM forecasts LIMIT 1"):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(q)
    db.close()


def test_revision_keeps_first_published_value(lab):
    e = lab.engine()
    e.cycle()
    d = pd.Timestamp("2026-12-16")
    e.journal.settle(lab.world.now, pd.Series({d: 4.20}))
    e.journal.settle(lab.world.now, pd.Series({d: 4.21}))
    j = e.journal.frame()
    assert (j.actual == 4.20).all() and (j.revised == 4.21).all()


def test_holiday_target(lab):
    lab.world.set("2026-11-25 10:00")   # veille de Thanksgiving : publication vendredi 27
    e = lab.engine()
    e.cycle()
    assert e.state["forecast"]["target_date"] == "2026-11-25"
    assert e.snapshot()["status"]["publication_at"] == "2026-11-27T13:00:00+00:00"
    lab.world.set("2026-11-26 12:00")
    e.cycle()
    assert e.state["forecast"]["target_date"] == "2026-11-25" and e.snapshot()["status"]["phase"] == "awaiting"


def test_one_source_down_keeps_everything_else(lab):
    e = lab.engine()
    e.cycle()
    ok_at = e.state["sources"]["fred"]["last_ok_at"]
    lab.world.down = {"fred"}
    lab.world.set("2026-12-16 13:50")
    e.cycle()
    src = {s["name"]: s for s in e.source_list()}
    assert src["fred"]["shown"] in ("ok", "late")                     # le visiteur voit l'âge des données, pas la panne
    assert src["fred"]["level"] == "down" and src["fred"]["last_ok_at"] == ok_at and not src["fred"]["ok"]
    assert src["nyfed_repo_ops"]["level"] == "ok" and e.snapshot()["status"]["stage"] == "final"


def test_everything_down_keeps_last_good_state_even_after_restart(lab):
    e = lab.engine()
    e.cycle()
    before = e.state["forecast"]
    lab.world.down = set(sources.SOURCES)
    lab.world.set("2026-12-16 14:05")
    e.cycle()
    again = lab.engine()   # redémarrage : le dernier état est servi avant tout calcul
    assert again.state["forecast"]["methods"][0]["pred"] == before["methods"][0]["pred"]
    r = lab.client(again).get("/api/state").json()
    assert r["headline"]["pred"] == before["methods"][0]["pred"] and all(s["level"] == "down" for s in r["sources"])


def test_corrupt_data_keeps_last_good_forecast(lab):
    e = lab.engine()
    e.cycle()
    good = e.state["forecast"]
    (e.raw_dir / "fred.csv").write_text("id,date,value\nIORB,xx,yy\n")
    lab.world.down = {"fred"}
    e.cycle()
    assert e.state["forecast"] == good and e.state["problem"]["code"] == "bad_data"


def test_cold_start_without_any_data(lab):
    lab.world.down = set(sources.SOURCES)
    e = lab.engine()
    c = lab.client(e)
    assert c.get("/api/state").json()["forecast"] is None           # avant tout cycle
    e.cycle()
    s = c.get("/api/state").json()
    assert s["forecast"] is None and s["problem"]["code"] == "missing_sources" and "fred" in s["problem"]["sources"]
    for u in ("/", "/api/methods", "/api/history", "/api/journal", "/api/sources", "/api/health", "/api/forecast", "/api/journal.csv"):
        assert c.get(u).status_code == 200, u
    assert c.post("/api/train", json={"groups": ["sofr"]}).status_code == 503
    lab.world.down = set()                                           # les API reviennent
    e.cycle()
    assert c.get("/api/state").json()["forecast"]["target_date"] == "2026-12-16"


def test_seed_is_shown_first_but_never_journalled(lab):
    e = lab.engine(seed_dir=sources.ROOT / "data" / "raw")
    e._seed()
    e.cycle(fetch=False)
    assert e.state["forecast"] and e.journal.frame().empty
    assert {s["level"] for s in e.source_list()} == {"unchecked"}


def test_background_thread_does_not_block_start(lab):
    gate = threading.Event()
    e = lab.engine(refresh=lambda only: (gate.wait(20), sources.refresh(lab.engine().raw_dir))[1])
    with TestClient(create_app(e, auto=True)) as c:
        h = c.get("/api/health").json()
        assert h["ok"] and not h["forecast_ready"]
        assert not e.cycle()            # un cycle tourne déjà : le second est refusé
        gate.set()
        for _ in range(100):
            if c.get("/api/health").json()["forecast_ready"]:
                break
            threading.Event().wait(.2)
        assert c.get("/api/health").json()["forecast_ready"]


# ---------- méthodes ----------
def test_broken_champion_falls_back_and_says_so(lab):
    lab.add(Broken, make("bonne", 1.0))
    lab.select("cassee", ["cassee", "bonne"])
    e = lab.engine()
    e.cycle()
    h = lab.client(e).get("/api/forecast").json()["headline"]
    assert h["name"] == "bonne" and h["reason"] == "champion_unavailable"
    assert next(m for m in e.state["forecast"]["methods"] if m["name"] == "cassee")["error"] == "RuntimeError"


def test_only_retained_methods_run_in_production(lab):
    lab.add(*[make(f"m{i}", i) for i in range(25)])
    e = lab.engine(max_live=6)
    e.cycle()
    assert len(e.state["forecast"]["methods"]) == 8       # 6 meilleures sur la validation + 2 références
    lab.select("m9", ["m9", "m3"])
    e.cycle()
    assert [m["name"] for m in e.state["forecast"]["methods"]] == ["m9", "m3", "policy_anchor", "persistence"]
    c = lab.client(e)
    d = c.get("/api/methods").json()
    assert len(d["methods"]) == 27 and d["methods"][0]["champion"] and d["selection"]["champion"] == "m9"
    assert c.get("/api/forecast").json()["headline"]["name"] == "m9"


def test_models_are_refitted_only_when_a_fixing_arrives(lab):
    fits = []

    class Counted(PolicyAnchor):
        name = "comptee"

        def fit(self, train):
            fits.append(train.index[-1])
            return super().fit(train)

        def predict(self, X, history):
            assert X[["sofr", "y_bp", "sofr_change_bp"]].isna().all(axis=None) and history.index[-1] < X.index[0]
            return super().predict(X, history)
    lab.add(Counted)
    e = lab.engine()
    e.cycle()
    lab.world.set("2026-12-16 13:50")
    e.cycle()
    assert len(fits) == 1
    lab.world.set("2026-12-17 08:02")
    e.cycle()
    assert [str(d.date()) for d in fits] == ["2026-12-15", "2026-12-16"]


def test_half_written_results_do_not_break_the_site(lab):
    e = lab.engine()
    c = lab.client(e)
    n = len(c.get("/api/methods").json()["methods"])
    (lab.results / "persistence.json").write_text('{"name": "persis')
    (lab.results / "selection.json").write_text("")
    (lab.results / "divers.json").write_text("[1, 2]")
    assert len(c.get("/api/methods").json()["methods"]) == n
    assert c.get("/api/methods/persistence").status_code == 200


def test_method_page_and_errors(lab):
    e = lab.engine()
    e.cycle()
    c = lab.client(e)
    d = c.get("/api/methods/persistence").json()
    assert set(d["metrics"]) == {"valid", "test", "fresh"} and len(d["replay"]["date"]) == len(d["replay"]["gain_cum_bp"])
    # le cumul doit redonner le gain moyen du fichier de résultats
    m = d["metrics"]
    total = sum(m[w]["n"] * m[w]["gain_vs_anchor"] for w in m)
    assert d["replay"]["gain_cum_bp"][-1] == pytest.approx(total, abs=1)
    assert c.get("/api/methods/inconnue").status_code == 404
    assert c.get("/api/methods/..%2Fselection").status_code == 404
    h = c.get("/api/history?days=30&method=persistence").json()
    assert len(h["sofr"]) == 30 and len(h["replay"]["pred"]) == 30 and h["issued"]["pred"][-1] is None


# ---------- sens, signal, explications ----------
def sensed(n="sens", p=(.1, .7, .2), shift=0):
    class S(PolicyAnchor):
        name, label, family = n, f"Méthode {n}", "direction"

        def predict(self, X, history):
            q = super().predict(X, history)
            q["p_down"], q["p_stable"], q["p_up"] = p
            return q

        def distribution(self, X, history):
            w = np.zeros(11)
            w[5 - shift - 1:5 - shift + 2] = p
            return w[None]
    return S


def rule(lab, **kw):
    p = lab.results / "selection.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["signal"] = {"method": "sens", "threshold": .65, "hit_rate_test": .8, "coverage_test": .2, "n_test": 60, "hits_test": 48, **kw}
    p.write_text(json.dumps(d), encoding="utf-8")


def test_probabilities_signal_and_scores(lab):
    lab.add(make("autre"), sensed())
    lab.select("autre", ["autre", "sens"])
    e = lab.engine()
    e.cycle()
    d = e.state["forecast"]["direction"]
    assert d["name"] == "sens" and d["signal"] is None                        # la championne n'en donne pas ; pas de règle, pas de signal
    assert d["distribution"] == {"change_bp": [-1, 0, 1], "p": [.1, .7, .2], "below": 0.0, "above": 0.0}
    rule(lab)
    lab.world.set("2026-12-16 13:50")
    e.cycle()
    g = e.state["forecast"]["direction"]["signal"]
    assert (g["sense"], g["p"], g["n_test"], g["hits_test"]) == ("stable", .7, 60, 48)
    lab.world.set("2026-12-17 08:02")
    e.cycle()
    j = e.journal.frame().query("target_date == '2026-12-16' and method == 'sens'").set_index("stage")
    assert np.isnan(j.signal["preliminary"]) and j.signal["final"] == 1 and j.p_stable["final"] == .7
    truth = int(np.sign(round((j.actual["final"] - j.prev["final"]) * 100)))
    s = {(x["name"], x["stage"]): x for x in e.journal.report()["senses"]}
    assert set(s) == {("sens", "preliminary"), ("sens", "final")}
    assert s["sens", "final"]["hit_rate"] == 100 * (truth == 0) and (s["sens", "final"]["signals"], s["sens", "final"]["signal_hits"]) == (1, int(truth == 0))


@pytest.mark.parametrize("kw", [{"threshold": .71}, {"threshold": None}, {"threshold": "x"}, {"method": "inconnue"}, {"method": None}])
def test_no_signal_without_a_met_rule(lab, kw):
    lab.add(sensed())
    lab.select("sens", ["sens"])
    rule(lab, **kw)
    e = lab.engine()
    e.cycle()
    assert e.state["forecast"]["direction"]["signal"] is None


def test_policy_day_is_relative_to_last_fixing_and_gives_no_signal(lab):
    lab.world.set("2026-12-10 13:50")                                          # +25 pb sur l'IORB ce jour-là
    lab.add(sensed(p=(0, 0, 1)))
    lab.select("sens", ["sens"])
    rule(lab)
    e = lab.engine()
    e.cycle()
    f = e.state["forecast"]
    assert f["target_date"] == "2026-12-10" and f["d_iorb_bp"] == 25
    assert f["direction"]["policy_move"] and f["direction"]["signal"] is None
    assert f["direction"]["distribution"]["change_bp"] == [26]                 # loi sur l'écart à l'ancre, affichée en variation
    lab.world.set("2026-12-11 08:02")
    e.cycle()
    assert e.journal.report()["senses"] == []


def test_real_direction_and_explaining_methods(lab):
    from sofr_lab.methods.direction import DirOrdinal
    from sofr_lab.methods.kernel import AnalogDaysFinal
    from sofr_lab.methods.structural import StructuralLiquidity
    lab.add(DirOrdinal, StructuralLiquidity, AnalogDaysFinal)
    lab.select("dir_ordinal", ["dir_ordinal", "struct_liquidity", "analog_days"])
    e = lab.engine()
    e.cycle()
    f = e.state["forecast"]
    m = {x["name"]: x for x in f["methods"]}
    d, law = m["dir_ordinal"]["proba"], m["dir_ordinal"]["distribution"]
    assert sum(d.values()) == pytest.approx(1, abs=.001) and sum(law["p"]) + law["below"] + law["above"] == pytest.approx(1, abs=.001)
    parts, days = f["explanations"]
    assert (parts["name"], days["name"]) == ("struct_liquidity", "analog_days")
    assert sum(p["bp"] for p in parts["parts"]) == pytest.approx(parts["raw_bp"], abs=.01) and round(parts["raw_bp"]) == parts["change_bp"]
    assert len(days["days"]) == 8 and max(x["date"] for x in days["days"]) < f["target_date"]


def test_failing_explanation_never_blocks_the_forecast(lab):
    class Bad(sensed()):
        def distribution(self, X, history):
            raise ValueError("cassé")

        def explain(self, d):
            raise ValueError("cassé")

        def analogues(self, X, history, n=10):
            return None
    lab.add(Bad)
    lab.select("sens", ["sens"])
    e = lab.engine()
    e.cycle()
    f = e.state["forecast"]
    assert f["explanations"] == [] and f["direction"]["proba"]["stable"] == .7 and f["direction"]["distribution"] is None


def test_old_journal_is_upgraded_in_place(tmp_path):
    from web.journal import SCHEMA
    p = tmp_path / "j.sqlite3"
    db = sqlite3.connect(p)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO forecasts (target_date, method, label, stage, issued_at, publication_at, data_through, prev, anchor, pred) VALUES"
               " ('2026-12-01','m','M','final','2026-12-01T20:00:00+00:00','2026-12-02T13:00:00+00:00','2026-11-30',4.0,4.0,4.01)")
    db.commit()
    db.close()
    for _ in range(2):                                                          # deux ouvertures : la migration est sans effet la seconde fois
        j = Journal(p)
    f = j.frame()
    assert len(f) == 1 and f.pred[0] == 4.01 and np.isnan(f.p_up[0])
    j.settle(ny("2026-12-02 09:00"), pd.Series({pd.Timestamp("2026-12-01"): 4.02}))
    assert j.report()["senses"] == [] and j.report()["scores"][0]["n"] == 1
    with pytest.raises(sqlite3.IntegrityError):
        sqlite3.connect(p).execute("UPDATE forecasts SET p_up = 1")


def test_refresh_plan_targets_only_what_is_awaited(lab):
    e = lab.engine()
    assert e.plan() is None
    e.cycle()                                                                   # 10h00 : complet
    n = lab.world.calls
    lab.world.set("2026-12-16 12:59")
    assert e.plan() == ["nyfed_repo_ops"]
    e.cycle()
    assert lab.world.calls == n + 1
    e.state["sources"]["fred"]["ok"] = False
    assert e.plan() == ["nyfed_repo_ops", "fred"]                               # une source en panne est retentée
    lab.world.set("2026-12-16 13:17")
    assert e.plan() is None                                                     # plus de 3 h depuis le dernier passage complet
    e.cycle()
    lab.world.down = {"nyfed_rates"}
    lab.world.set("2026-12-17 08:02")
    assert e.plan() is None                                                     # le matin : complet
    e.cycle()
    lab.world.set("2026-12-17 08:07")
    assert e.plan() == ["nyfed_rates"]                                          # puis seulement le fixing attendu


def test_notebook_is_found_and_served(lab):
    c = lab.client(lab.engine())
    n = c.get("/api/methods/policy_anchor").json()["notebook"]
    if n:
        assert "baselines" in (sources.ROOT / "notebooks" / n).read_text(encoding="utf-8")
        assert c.get(f"/api/notebooks/{n}").status_code == 200
    for bad in ("absent.ipynb", "..%2Frequirements.txt", "%2Fetc%2Fpasswd"):
        assert c.get(f"/api/notebooks/{bad}").status_code == 404


# ---------- états dégradés ----------
def test_partial_answer_is_shown_and_retried(lab):
    lab.world.partial = {"fred": ["VIXCLS"]}
    e = lab.engine()
    e.cycle()
    s = {x["name"]: x for x in lab.client(e).get("/api/sources").json()["sources"]}
    assert s["fred"]["level"] == "partial" and s["fred"]["partial"] == ["VIXCLS"] and s["fred"]["ok"]
    assert e.plan() == ["nyfed_repo_ops", "fred"]
    lab.world.partial = {}
    lab.world.set("2026-12-16 11:00")
    e.cycle()
    assert {x["name"]: x for x in e.source_list()}["fred"]["level"] == "ok"


def test_fed_decision_missing_from_fred(lab):
    """Le 10/12/2026 : +25 pb. FRED s'arrête au 9 ; la facilité repo du 10 au matin révèle la décision."""
    lab.world.hide = {"fred": lambda v: v["id"].isin(["IORB", "DFEDTARU", "DFEDTARL"]) & (v["date"] >= "2026-12-10")}
    lab.world.set("2026-12-10 08:05")                                          # avant 8h30 : rien pour rattraper
    e = lab.engine()
    e.cycle()
    f = e.state["forecast"]
    assert f["policy_stale"] and not f["policy_from_repo"] and f["d_iorb_bp"] == 0
    lab.world.set("2026-12-10 08:35")
    e.cycle()
    f = e.state["forecast"]
    assert not f["policy_stale"] and f["policy_from_repo"] and f["d_iorb_bp"] == 25
    assert next(m for m in f["methods"] if m["name"] == "policy_anchor")["change_bp"] == 25


def test_missing_treasury_announcements_are_visible(lab):
    lab.add(sensed())
    lab.select("sens", ["sens"])
    rule(lab)
    lab.world.set("2026-12-16 13:50")
    e = lab.engine()
    e.cycle()
    assert e.state["forecast"]["degraded"] == [] and e.state["forecast"]["direction"]["signal"]
    lab.world.down = {"treasurydirect_recent"}                                  # panne courte : l'historique reçu suffit
    lab.world.set("2026-12-17 13:50")
    e.cycle()
    assert e.state["forecast"]["degraded"] == []
    lab.world.set("2026-12-22 13:50")                                          # dernière annonce reçue : 15 décembre
    e.cycle()
    f = e.state["forecast"]
    h = lab.client(e).get("/api/forecast").json()["headline"]
    assert (h["name"], h["reason"]) == ("policy_anchor", "treasury_missing")
    assert f["direction"] is None and f["explanations"] == []
    assert {m["name"]: m["incomplete"] for m in f["methods"]} == {"sens": True, "policy_anchor": False, "persistence": False}
    assert f["degraded"] == [{"key": "issuance", "since": "2026-12-15"}]
    j = e.journal.frame()
    now = j[j.target_date == f["target_date"]]
    assert now[now.headline == 1].method.tolist() == ["policy_anchor"] and set(now.signal.dropna()) == {0}   # le journal suit l'affichage
    assert j[(j.target_date == "2026-12-16") & (j.headline == 1)].method.tolist() == ["sens"]
    assert set(now.degraded) == {"issuance"} and j[j.target_date == "2026-12-16"].degraded.isna().all()


def test_hole_between_the_two_treasury_sources(lab):
    lab.world.hide = {"treasurydirect_recent": lambda v: v["announcemt_date"] < "2026-11-20"}
    e = lab.engine()
    e.cycle()
    d = e.state["forecast"]["degraded"]
    assert [x["key"] for x in d] == ["issuance_gap"] and d[0]["since"] < "2026-10-30" and d[0]["until"] >= "2026-11-20"


def test_shipped_snapshot_alone_never_enters_the_journal(lab):
    lab.world.down = set(sources.SOURCES)
    e = lab.engine(seed_dir=sources.ROOT / "data" / "raw")
    lab.world.set("2026-12-22 13:47")
    e._seed()
    e.cycle()
    assert e.state["forecast"] and e.journal.frame().empty
    lab.world.down = set()
    e.cycle()
    assert not e.journal.frame().empty


# ---------- démarrage à vide, à travers les vrais clients ----------
class FakeApis:
    """Réponses JSON ou CSV au format lu par sources.py, fabriquées depuis l'instantané."""

    def __init__(self):
        self.today = "2026-12-22"

    @staticmethod
    def rows(d, names):
        d = d[list(names)].rename(columns=names).astype(object)
        return d.where(d.notna(), None).to_dict("records")

    def get(self, url, params=None, timeout=None):
        p, name = params or {}, url.rsplit("/", 1)[-1]
        text = body = None
        if "/rates/" in url:
            d = SNAP["nyfed_rates"]
            d = d[(d.series == url.split("/")[-2]) & (d.date >= p["startDate"])]
            body = {"refRates": self.rows(d, {"date": "effectiveDate", "rate": "percentRate", "p1": "percentPercentile1", "p25": "percentPercentile25",
                                              "p75": "percentPercentile75", "p99": "percentPercentile99", "volume_bn": "volumeInBillions"})}
        elif "/rp/results" in url:
            d = SNAP["nyfed_repo_ops"]
            ops = self.rows(d[(d.op >= p["startDate"]) & (d.op <= p["endDate"])], {"id": "operationId", "op": "operationDate", "settle": "settlementDate", "mat": "maturityDate",
                            "type": "operationType", "term": "term", "days": "termCalenderDays", "close": "closeTime", "upd": "lastUpdated",
                            "submitted": "totalAmtSubmitted", "accepted": "totalAmtAccepted", "cpty": "acceptedCpty", "details": "details"})
            for o in ops:
                o["details"] = [dict(zip(("securityType", "amtAccepted", "percentOfferingRate", "percentAwardRate"), x.split(":"))) for x in (o["details"] or "").split("|") if x]
            body = {"repo": {"operations": ops}}
        elif "/soma/" in url:
            body = {"soma": {"summary": SNAP["nyfed_soma"].to_dict("records")}}
        elif "fredgraph" in url:
            d = SNAP["fred"]
            text = d[(d.id == p["id"]) & (d.date >= p["cosd"])][["date", "value"]].to_csv(index=False)
        elif "operating_cash" in url:
            body = {"data": self.rows(SNAP["treasury_tga"], {"date": "record_date", "type": "account_type", "open": "open_today_bal", "close": "close_today_bal"}), "meta": {"total-pages": 1}}
        elif "auctions_query" in url:
            d = SNAP["treasury_auctions"]
            body = {"data": self.rows(d, {c: c for c in sources.AUCTION_COLS}), "meta": {"total-pages": 1}}
        elif "TA_WS" in url:
            d = SNAP["treasurydirect_recent"]
            body = self.rows(d[d.src == name], {"cusip": "cusip", "security_type": "securityType", "security_term": "securityTerm", "announcemt_date": "announcementDate",
                             "auction_date": "auctionDate", "issue_date": "issueDate", "maturity_date": "maturityDate", "offering_amt": "offeringAmount", "total_accepted": "totalAccepted"})

        class R:
            status_code = 200
            raise_for_status = staticmethod(lambda: None)
        R.text, R.json = text, staticmethod(lambda: body)
        return R


def test_first_start_without_snapshot_rebuilds_the_same_panel(tmp_path, monkeypatch):
    from sofr_lab.panel import FEATURES, build_panel
    monkeypatch.setattr(sources, "_session", FakeApis())
    st = sources.refresh(tmp_path / "raw")
    assert all(s["ok"] and "partial" not in s for s in st.values()), st
    got, ref = build_panel(sources.load_raw(tmp_path / "raw")), build_panel(SNAP)
    assert got.index.equals(ref.index)
    bad = [c for c in ["sofr", "anchor", *FEATURES] if not np.isclose(got[c].astype(float), ref[c].astype(float), equal_nan=True, atol=1e-6).all()]
    assert not bad


# ---------- lancement local ----------
def test_launcher_picks_a_free_port_and_recognises_a_running_site(lab, monkeypatch):
    import socket

    from web import launch
    with socket.socket() as s:
        s.bind((launch.HOST, 0))
        s.listen()
        busy = s.getsockname()[1]
        port, running = launch.choose(busy)
        assert port > busy and not running                                      # occupé par un autre programme
        monkeypatch.setattr(launch, "answers", lambda p: p == busy)
        assert launch.choose(busy) == (busy, True)                              # occupé par notre site


def test_windows_launcher_file():
    raw = (sources.ROOT / "lancer.bat").read_bytes()
    assert raw.isascii() and raw.count(b"\n") == raw.count(b"\r\n")
    text = raw.decode()
    labels = {x[1:].strip() for x in text.splitlines() if x.startswith(":")}
    jumps = {x.split("goto ")[1].strip() for x in text.splitlines() if "goto " in x and not x.startswith("rem")}
    assert jumps <= labels and 'cd /d "%~dp0"' in text


# ---------- atelier ----------
def test_workshop_runs_isolated(lab):
    e = lab.engine()
    e.cycle()
    c = lab.client(e)
    before = json.dumps(e.state, sort_keys=True)
    r = c.post("/api/train", json={"groups": ["calendar", "sofr"], "model": "ridge", "regularisation": "forte"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["windows"]["valid"]["mae_anchor"] == pytest.approx(0.7798) and d["forecast"]["target_date"] == "2026-12-16"
    assert json.dumps(e.state, sort_keys=True) == before and "atelier" not in set(e.journal.frame()["method"])


@pytest.mark.parametrize("body", [{"groups": []}, {"groups": ["../x"]}, {"groups": ["sofr"], "model": "rm"}, {"groups": ["sofr"], "years": 99},
                                  {"groups": ["sofr"], "n": 1}, {"groups": ["sofr"] * 50}])
def test_workshop_rejects_bad_input(lab, body):
    assert lab.client(lab.engine()).post("/api/train", json=body).status_code == 422


def test_workshop_is_stopped_at_the_deadline(lab, monkeypatch):
    e = lab.engine()
    e.cycle()
    monkeypatch.setattr(settings, "TRAIN_TIMEOUT", 1)
    c = lab.client(e)
    assert c.post("/api/train", json={"groups": ["sofr"], "model": "trees"}).status_code == 504
    assert c.post("/api/train", json={"groups": ["sofr"], "model": "trees"}).status_code == 504  # le verrou est bien rendu


def test_importing_the_server_writes_nothing(tmp_path):
    import os
    import subprocess
    import sys
    state = tmp_path / "etat"
    env = os.environ | {"SOFR_LAB_STATE": str(state), "SOFR_LAB_JOURNAL": "", "SOFR_LAB_AUTO_REFRESH": "0"}
    code = "import web.server, pathlib, sys; p = pathlib.Path(sys.argv[1]); assert not p.exists(); web.server.app; assert (p / 'journal.sqlite3').exists()"
    subprocess.run([sys.executable, "-c", code, str(state)], cwd=sources.ROOT, env=env, check=True)


def test_errors_are_sent_as_codes(lab, monkeypatch):
    e = lab.engine()
    c = lab.client(e)
    assert c.get("/api/methods/absente").json()["detail"] == {"code": "method_unknown"}
    assert c.get("/api/notebooks/absent.ipynb").json()["detail"] == {"code": "notebook_unknown"}
    assert c.post("/api/train", json={"groups": ["sofr"]}).json()["detail"] == {"code": "not_ready"}
    e.cycle()
    monkeypatch.setattr(settings, "TRAIN_TIMEOUT", 1)
    assert c.post("/api/train", json={"groups": ["sofr"], "model": "trees"}).json()["detail"] == {"code": "timeout", "seconds": 1}


# ---------- français et anglais ----------
STATIC = sources.ROOT / "web" / "static"
FR, EN, CONTENT = (json.loads((STATIC / "i18n" / f"{n}.json").read_text(encoding="utf-8")) for n in ("fr", "en", "content.en"))
FRENCH = re.compile(r"[éèêëàâùûîïôçœ«»]|\b(le|la|les|des|du|une|est|sont|pour|avec|dans|qui|sans|mais|jours?|taux|sur|et|au|aux|pb|Md)\b", re.I)


def texts(v):
    return [v] if isinstance(v, str) else list(v.values())


def test_both_languages_have_the_same_keys():
    assert set(FR) == set(EN), f"clés dans une seule langue : {sorted(set(FR) ^ set(EN))}"
    for k in FR:
        assert type(FR[k]) is type(EN[k]), k
        if isinstance(FR[k], dict):
            assert set(FR[k]) == set(EN[k]) == {"one", "other"}, k
        holes = [set(re.findall(r"{(\w+)}", " ".join(texts(d[k])))) for d in (FR, EN)]
        assert holes[0] == holes[1], f"{k} : paramètres différents {holes}"
        assert all(x.strip() for x in texts(FR[k]) + texts(EN[k])), f"{k} : texte vide"


def test_english_texts_contain_no_french():
    bad = {k: x for k, v in EN.items() for x in texts(v) if FRENCH.search(x)}
    bad |= {f"{n}.{f}": v["en"] for n, m in CONTENT["methods"].items() for f, v in m.items() if FRENCH.search(v["en"])}
    bad |= {k: v for part in ("families", "texts") for k, v in CONTENT[part].items() if FRENCH.search(v)}
    assert not bad


def test_every_name_sent_by_the_server_is_translated():
    from sofr_lab.panel import FEATURE_GROUPS
    from web import workshop
    from web.insight import FLAGS
    need = [f"var.{c}" for g in FEATURE_GROUPS.values() for c in g] + [f"group.{g}{x}" for g in FEATURE_GROUPS for x in ("", "_text")]
    need += [f"source.{n}.{x}" for n in sources.SOURCES for x in ("label", "provider", "content")]
    need += [f"tag.{x}" for x in (*FLAGS, "coupons", "policy")] + [f"lab.model.{m}{x}" for m in workshop.MODELS for x in ("", "_text")]
    need += [f"lab.reg.{x}" for x in workshop.STRENGTH] + [f"win.{w}{x}" for w in evaluation.WINDOWS for x in ("", "_note")]
    need += [f"level.{x}" for x in ("ok", "late", "partial", "missing", "unchecked")]
    need += [f"home.why_{x}" for x in ("champion", "champion_unavailable", "best_valid", "reference", "treasury_missing")]
    assert not [k for k in need if k not in FR]


def test_every_key_used_by_the_pages_exists():
    code = "".join(p.read_text(encoding="utf-8") for p in [*STATIC.glob("*.js"), STATIC / "index.html"])
    spaces = {k.split(".")[0] for k in FR}
    used = {k for k in re.findall(r'"([a-z_]+(?:\.[A-Za-z0-9_]+)+)"', code) if k.split(".")[0] in spaces and not k.endswith("_")}
    assert len(used) > 200 and not used - set(FR)


def test_pages_hold_no_hard_coded_french():
    for p in STATIC.glob("*.js"):
        code = re.sub(r"/\*.*?\*/|(?<![:\"'])//[^\n]*", "", p.read_text(encoding="utf-8"), flags=re.S)
        strings = [x for m in re.findall(r'"([^"\n]*)"|`([^`]*)`', code) for x in m if x]
        assert not [x for x in strings if re.search(r"[éèêàçù«»]", x)], p.name


def test_every_method_has_an_english_translation():
    """Échoue quand une méthode arrive, ou quand son texte français change : compléter web/static/i18n/content.en.json."""
    from sofr_lab.methods import registry
    cat, bad = Catalog(sources.ROOT / "results"), []
    known = {m["name"]: m for m in cat.methods()}
    assert set(registry()) <= set(known)
    for n, m in known.items():
        tr = CONTENT["methods"].get(n, {})
        bad += [f"{n}.{f}" for f in ("label", "description", "notes") if m[f] and not (tr.get(f, {}).get("fr") == m[f] and tr[f]["en"])]
        bad += [f"famille {m['family']}"] if m["family"] not in CONTENT["families"] else []
        bad += [f"avis {m['verdict']}"] if m["verdict"] and not m["verdict_en"] and m["verdict"] not in CONTENT["texts"] else []
    sel = cat.selection() or {}
    if sel.get("summary_fr") and not sel.get("summary_en") and sel["summary_fr"] not in CONTENT["texts"]:
        bad.append("résumé du bilan (summary_fr)")
    assert not bad, bad


def test_no_open_cors_and_no_docs(lab):
    c = lab.client(lab.engine())
    r = c.get("/api/health", headers={"Origin": "https://ailleurs.example"})
    assert "access-control-allow-origin" not in r.headers and "default-src 'self'" in r.headers["content-security-policy"]
    assert c.get("/docs").status_code == 404
