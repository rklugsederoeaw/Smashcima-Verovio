"""Orte von Datensätzen und Arbeitsordnern auf dem eigenen Rechner. Im Repo steht kein Pfad.

Die Werte stehen in pfade_lokal.json neben dieser Datei (nicht im Repo, Vorlage: pfade_beispiel.json)
oder in einer Umgebungsvariablen gleichen Namens; die Variable geht vor.
"""

import json
import os
from pathlib import Path

_DATEI = Path(__file__).parent / "pfade_lokal.json"
_LOKAL = json.loads(_DATEI.read_text(encoding="utf-8")) if _DATEI.exists() else {}


def pfad(name: str) -> Path:
    """Fehlt der Eintrag, kommt ein Pfad zurück, den es nicht gibt: Der Fehler nennt dann den Namen."""
    return Path(os.environ.get(name) or _LOKAL.get(name) or f"NICHT_GESETZT/{name}")
