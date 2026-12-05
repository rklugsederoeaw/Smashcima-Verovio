"""Schritt 4: Einträge entfernen, deren Ziel einen Takt-, Tonart- oder Schlüsselwechsel nennt, den Verovio nicht zeichnet.

    .venv/bin/python prototype/gt_4_wechsel.py DIR      danach Schritt 3 erneut (neue Prüfsummen)

Verovio lässt Taktangaben weg, die im MusicXML nur für eine Notenzeile stehen (<time number="2">) oder unsichtbar sind.
Schritt 2 vergleicht nur den Systemanfang. Vorankündigungen am Systemende stehen im Bild, aber nie im Ziel; das bleibt so.
Die alte Liste wird gesichert, ein zweiter Aufruf ändert nichts mehr.
"""
import json
import random
import signal
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import xml.etree.ElementTree as ET

import verovio

import gt_2_rendern as R
from pfade import pfad

TAB = pfad("LMX_KUERZEL")
SVG = "{http://www.w3.org/2000/svg}"


def fehlt(a):
    """-> (ID, was das Ziel nennt und das Bild nicht hat)"""
    d, k, z, inv = a
    verovio.setDefaultResourcePath(str(Path(verovio.__file__).parent / "data"))    # gilt je Thread, Pool forkt aus einem Nebenthread
    verovio.enableLog(verovio.LOG_OFF)
    R.G["dir"] = d
    signal.alarm(120)
    svg = R.satz(k, random.Random(1), 5)
    signal.alarm(0)
    assert svg, f"{k['name']}: Verovio lädt nicht"
    ist = lambda e, c: c in (e.get("class") or "").split() and next(e.iter(SVG + "use"), None) is not None  # noqa: E731
    system = [g for g in ET.fromstring(svg).iter(SVG + "g") if "system" in (g.get("class") or "").split()][k["system"]]
    takte = [g for g in system.iter(SVG + "g") if "measure" in (g.get("class") or "").split()]
    im_bild = {(j, c) for j, t in enumerate(takte) for g in t.iter(SVG + "g") for c in ("meterSig", "keySig") if ist(g, c)}
    m, im_ziel, schluessel = -1, set(), 0
    for w in (inv[x] for x in z["ziel_noten"].split()[1:]):
        m += w == "measure"
        j = m % len(takte)
        if w.startswith("beats:"):
            im_ziel.add((j, "meterSig"))
        if w.startswith("key:") and j:
            im_ziel.add((j, "keySig"))
        schluessel += w.startswith("clef:")
    g = sorted(im_ziel - im_bild)
    n = schluessel - sum(ist(e, "clef") for e in system.iter(SVG + "g"))
    return z["id"], g + [("Schlüssel", n)] * (n > 0)


def main():
    d = Path(sys.argv[1])
    inv = {v["kuerzel"]: k for k, v in json.loads(TAB.read_text())["tabelle"].items()}
    zeilen = (d / "liste.jsonl").read_text(encoding="utf-8").splitlines()
    Z = [json.loads(z) for z in zeilen]
    K = {k["name"]: k for k in json.loads((d / "kandidaten.json").read_text())}
    with Pool(14) as p:
        weg = {i: g for i, g in p.imap_unordered(fehlt, [(d, K[Path(z["bild"]).stem], z, inv) for z in Z], chunksize=8) if g}
    print(d.name, len(Z), "Systeme,", len(weg), "entfernt", json.dumps(weg, ensure_ascii=False))
    if weg:
        (d / f"liste_vor_wechselpruefung_{time.strftime('%Y%m%d_%H%M%S')}.jsonl").write_text("\n".join(zeilen) + "\n", encoding="utf-8")
        (d / "liste.jsonl").write_text("".join(t + "\n" for t, z in zip(zeilen, Z) if z["id"] not in weg), encoding="utf-8")


if __name__ == "__main__":
    main()
