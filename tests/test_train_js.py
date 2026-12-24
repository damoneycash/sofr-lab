"""L'atelier du site publié s'entraîne dans le navigateur (web/static/train.js) : il doit donner les résultats de la version Python."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sofr_lab.panel import FEATURE_GROUPS, load_panel
from web import workshop

JS = Path(workshop.__file__).parent / "static" / "train.js"
RUN = """import { readFileSync, copyFileSync } from 'node:fs';
copyFileSync(process.argv[2], process.argv[3] + '/train.mjs');
const { train } = await import(process.argv[3] + '/train.mjs');
console.log(JSON.stringify(train(JSON.parse(readFileSync(process.argv[3] + '/panel.json')), JSON.parse(process.argv[4]))));"""

CASES = [
    ({"groups": ["sofr", "calendar"], "model": "ridge", "regularisation": "moyenne", "years": 0}, 1e-3),
    ({"groups": list(FEATURE_GROUPS), "model": "ridge", "regularisation": "faible", "years": 2}, 1e-3),
    ({"groups": ["sofr", "calendar"], "model": "huber", "regularisation": "moyenne", "years": 0}, .005),
    ({"groups": ["sofr", "calendar"], "model": "trees", "regularisation": "moyenne", "years": 4}, 1e-3),
]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js absent")
@pytest.mark.parametrize("cfg,tol", CASES, ids=lambda x: x["model"] + str(len(x["groups"])) if isinstance(x, dict) else "")
def test_browser_training_matches_python(tmp_path, cfg, tol):
    panel = load_panel()
    data = workshop.dataset(panel)
    for c, v in data["columns"].items():      # mêmes nombres des deux côtés : le fichier publié garde 12 chiffres
        panel[c] = [float("nan") if x is None else x for x in v]
    panel.to_pickle(tmp_path / "panel.pkl")
    (tmp_path / "panel.json").write_text(json.dumps(data, allow_nan=False))
    (tmp_path / "run.mjs").write_text(RUN)
    p = subprocess.run(["node", str(tmp_path / "run.mjs"), str(JS), str(tmp_path), json.dumps(cfg)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    js, py = json.loads(p.stdout), workshop.run(tmp_path / "panel.pkl", cfg, 300)
    for w in ("valid", "test"):
        a, b = js["windows"][w], py["windows"][w]
        assert set(a) == set(b) and a["n"] == b["n"]
        assert a["mae_anchor"] == b["mae_anchor"] and a["p_vs_persistence"] == pytest.approx(b["p_vs_persistence"], abs=.02)
        assert a["mae"] == pytest.approx(b["mae"], abs=tol) and a["cover80"] == pytest.approx(b["cover80"], abs=2)
        if cfg["model"] != "huber":
            assert a == pytest.approx(b, abs=2e-3)
    assert js["replay"]["date"] == py["replay"]["date"] and ("forecast" in js) == ("forecast" in py)
    if "forecast" in py:
        assert js["forecast"]["pred"] == pytest.approx(py["forecast"]["pred"], abs=.003)
