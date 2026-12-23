"""Où en est-on dans le cycle du fixing ? Tout est raisonné à l'heure de New York.

Pour un fixing du jour J : résultats ON RRP vers 13h15 le jour J, dernière opération repo de la Fed vers 13h45,
publication du SOFR de J vers 8h00 le jour ouvré suivant.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from sofr_lab.calendar import BDAY, HOLIDAYS, next_fixing_date

NY = ZoneInfo("America/New_York")
FIXING_AT, EFFR_AT, RRP_AT, SRF_AT, PROTOCOL_AT = time(8, 0), time(9, 0), time(13, 15), time(13, 45), time(16, 30)
SRF_GRACE = time(14, 30)  # au-delà, on n'attend plus l'opération repo de l'après-midi


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def at(day, t: time) -> datetime:
    return datetime.combine(pd.Timestamp(day).date(), t, tzinfo=NY)


def publication(target) -> datetime:
    return at(next_fixing_date(target), FIXING_AT)


def is_business_day(day: date) -> bool:
    ts = pd.Timestamp(day)
    return ts.weekday() < 5 and ts not in HOLIDAYS


def expected_last_fixing(now: datetime) -> pd.Timestamp:
    """Dernier jour dont le SOFR devrait déjà être publié."""
    ny = now.astimezone(NY)
    today = pd.Timestamp(ny.date())
    last_pub = today if is_business_day(ny.date()) and ny.time() >= FIXING_AT else today - BDAY
    return last_pub - BDAY


def status(now: datetime, target: str, rrp_received: bool, srf_received: bool) -> dict:
    """Statut d'une prévision, recalculé à chaque requête (il dépend de l'heure, pas seulement des données)."""
    pub = publication(target)
    final = rrp_received and (srf_received or now >= at(target, SRF_GRACE))
    if now >= pub:
        phase = "overdue"        # le fixing aurait dû arriver : la prévision n'en est plus une
    elif now.astimezone(NY).date() < pd.Timestamp(target).date():
        phase = "early"
    elif now >= at(target, PROTOCOL_AT):
        phase = "awaiting"       # journée close, on attend la publication
    else:
        phase = "day"
    late = max(0, len(pd.date_range(pd.Timestamp(target), expected_last_fixing(now), freq=BDAY)))
    steps = [("rrp", at(target, RRP_AT), rrp_received), ("srf", at(target, SRF_AT), srf_received), ("fixing", pub, False)]
    return {"stage": "final" if final else "preliminary", "phase": phase, "target_date": str(pd.Timestamp(target).date()),
            "publication_at": iso(pub), "missing_fixings": late if phase == "overdue" else 0,
            "steps": [{"key": "previous", "at": iso(at(target, FIXING_AT)), "received": True, "due": True}]
            + [{"key": k, "at": iso(t), "received": bool(r), "due": now >= t} for k, t, r in steps]}


def next_delay(now: datetime, target: str | None, rrp: bool, srf: bool, any_failed: bool) -> float:
    """Secondes avant le prochain passage : serré autour des publications, espacé le reste du temps."""
    ny = now.astimezone(NY)
    business = is_business_day(ny.date())
    delay = 3600.0 if business and time(7) <= ny.time() < time(18) else 3 * 3600.0
    if business:
        for t in (FIXING_AT, EFFR_AT, RRP_AT, SRF_AT, PROTOCOL_AT):
            wait = (at(ny.date(), t) - now).total_seconds() + 100  # marge : l'API suit la publication de peu
            if wait > 0:
                delay = min(delay, wait)
    if any_failed:
        delay = min(delay, 900)
    if target is None:
        return max(60.0, min(delay, 600))
    since = (now - publication(target)).total_seconds()
    if since >= 0:
        delay = min(delay, 300 if since < 3 * 3600 else 1200)
    for received, t in ((rrp, RRP_AT), (srf, SRF_AT)):
        if not received and timedelta(0) <= now - at(target, t) < timedelta(hours=1):
            delay = min(delay, 300)
    return max(60.0, delay)
