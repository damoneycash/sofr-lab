"""Réglages lus dans l'environnement. Aucun secret n'est exposé par l'API."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # .env facultatif, pratique en local
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


# État du site : dernier calcul, panel, journal. À placer sur un volume persistant en production.
STATE_DIR = Path(os.getenv("SOFR_LAB_STATE") or ROOT / "data" / "web")
JOURNAL_DB = Path(os.getenv("SOFR_LAB_JOURNAL") or STATE_DIR / "journal.sqlite3")
# Cache des API propre au site : data/raw reste l'instantané figé qui a servi aux notebooks.
RAW_DIR = Path(os.getenv("SOFR_LAB_RAW") or STATE_DIR / "raw")
# Instantané livré avec l'application, copié au premier démarrage si le cache est vide.
SEED_DIR = Path(os.getenv("SOFR_LAB_SEED") or ROOT / "data" / "raw")
AUTO_REFRESH = os.getenv("SOFR_LAB_AUTO_REFRESH", "1") != "0"
MAX_LIVE = _int("SOFR_LAB_MAX_LIVE", 8)            # méthodes calculées en direct tant que selection.json n'existe pas
TRAIN_TIMEOUT = _int("SOFR_LAB_TRAIN_TIMEOUT", 60)  # secondes, atelier
