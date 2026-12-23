"""Lancement local en un geste : trouve un port libre, démarre le site, ouvre le navigateur quand il répond.

Utilisé par lancer.bat ; marche aussi sous Linux et macOS : python -m web.launch
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

HOST = "127.0.0.1"  # jamais exposé au réseau local, donc pas de question du pare-feu Windows


def answers(port: int) -> bool:
    """Vrai si c'est bien notre site qui répond sur ce port."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{HOST}:{port}/api/health", timeout=2) as r:
            return "forecast_ready" in json.loads(r.read())
    except Exception:
        return False


def free(port: int) -> bool:
    with socket.socket() as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
            return True
        except OSError:
            return False


def choose(first: int = 8000, count: int = 20) -> tuple[int, bool]:
    """(port, déjà lancé ?)"""
    for port in range(first, first + count):
        if free(port):
            return port, False
        if answers(port):
            return port, True
    raise SystemExit(f"Aucun port libre entre {first} et {first + count - 1}. Fermez un autre programme, puis relancez.")


def open_when_ready(port: int, limit: float = 180) -> None:
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if answers(port):
            webbrowser.open(f"http://{HOST}:{port}")
            return
        time.sleep(.5)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    port, running = choose(int(os.getenv("PORT") or 8000))
    url = f"http://{HOST}:{port}"
    if running:
        print(f"Le site tourne déjà : {url}")
        webbrowser.open(url)
        return
    print(f"Le site démarre : {url}\nLaissez cette fenêtre ouverte. Pour arrêter : Ctrl+C, ou fermez-la.\n", flush=True)
    threading.Thread(target=open_when_ready, args=(port,), daemon=True).start()
    import uvicorn

    uvicorn.run("web.server:app", host=HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
