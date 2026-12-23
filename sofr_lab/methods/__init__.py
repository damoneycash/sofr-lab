"""Registre : chaque fichier de ce dossier définit METHODS = [ClasseDeMethode, ...].

Le site charge ce registre : ajouter un fichier suffit pour rendre une méthode disponible.
"""
from __future__ import annotations

import importlib
import logging
import pkgutil


def registry() -> dict[str, type]:
    out = {}
    for m in pkgutil.iter_modules(__path__):
        try:
            mod = importlib.import_module(f"{__name__}.{m.name}")
        except Exception as exc:  # une méthode cassée ou une dépendance absente ne bloque pas les autres
            logging.getLogger("sofr_lab.methods").warning("%s ignoré : %s", m.name, exc)
            continue
        for cls in getattr(mod, "METHODS", []):
            out[cls.name] = cls
    return out
