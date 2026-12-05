"""Bruckner-Hand, Schritt 3: Capella-Systeme in seiner Schrift zeichnen.

    .venv/bin/python prototype/bruckner_3_rendern.py AUSORDNER [--n 20] [--quelle awnmushs19478] [--pool capella_v3]
Musik und Satz kommen aus dem Pool, Zeichen und Gewohnheiten aus bruckner_2_ausschneiden.py. Fehlende Zeichen (Schlüssel, Taktziffern)
kommen aus den historischen Händen von OmniOMR. Der Pool wird nur gelesen.
"""
import argparse
import json
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import gt_2_rendern as R  # noqa: E402
from bruckner_2_ausschneiden import doppelt  # noqa: E402
from pfade import pfad  # noqa: E402
import verovio_handwriting as V  # noqa: E402

OUT = Path(__file__).parent / "out" / "bruckner"
MIN = 20          # seltenere Zeichen kommen aus den anderen historischen Händen
SCHLUESSEL = ("smufl::gClef", "smufl::fClef", "smufl::cClef")
# am Bild gemessen (BGR): Tinte, vorgedruckte Linien; helle, unblaue Papiere
STIL = dict(tinte=(34, 44, 58), linie=(128, 152, 182), linie_breite=2, taktstrich=2.7, kraft=.6, feder=(.7, .95),
            # gemessen: Balken steigen nach rechts (Grad bei Hälsen ab, auf, Streuung), Hälse ragen durch den Balken, Taktstriche in eigener, hellerer Tinte
            balken=(11.5, 7, 4), ueberstand=(.28, .38), takt_farbe=(78, 92, 116), takt_welle=.06)
ZIFFERN_OHNE = {4: (0, 7, 8, 9, 13), 8: (7,)}
HOHL_OHNE = {8, 25, 29, 33, 38, 40, 50, 65, 66, 101, 117, 121, 126, 127, 141, 163, 166, 173, 180, 182, 188, 202, 213, 218, 219, 245}    # nach Ansicht aussortiert
# Fehlgriffe des Detektors (Doppelkreuz als Kreuz, Sechzehntelpause als Achtelpause, Kleckse), alle Blätter 2026-12-04 durchgesehen
OHNE = {"accidentalSharp": {28, 35, 45, 53, 56, 75, 76, 87, 94, 112, 206, 219, 232}, "accidentalFlat": {70, 252, 261, 502, 616, 741, 1020, 1091},
        "accidentalNatural": {395, 864, 892}, "restQuarter": {96, 117, 118, 123, 126, 154, 158, 183, 206, 209, 216, 217, 221, 320, 328, 330, 366, 387, 407, 416},
        "rest8th": {14, 69, 113, 149, 154, 182, 227, 239, 283, 306, 331, 599, 649}, "rest16th": {41, 70, 82, 91, 98, 100, 102, 154}}
PAPIER = (188, 208, 224)        # Mittel leerer Stellen in WAB 106, wird je Bild etwas verändert


def lueckenlos(a):
    """Hals ohne Aussetzer; sonst wirkt er beim Zeichnen gepunktet."""
    p = cv2.blur((a.unpack().sprites[0].bitmap[..., 3].max(1) / 255).astype(np.float32).reshape(-1, 1), (1, 3))[2:-2, 0]
    return p.min() > .35 and p.std() < .15


def zwei(a):
    """Anteil der Spalten rechts vom Hals, in denen zwei Striche deutlich getrennt übereinander stehen."""
    A = a.unpack().sprites[0].bitmap[..., 3] > 110
    y = [np.flatnonzero(s) for s in A[:, max(3, A.shape[1] // 4):].T if s.any()]
    return sum(np.diff(v).max(initial=0) > 4 for v in y) / max(len(y), 1)


def faehnchen(G):
    """Achtel mit genau einem Strich; daraus Sechzehntel neu zusammengesetzt, nur mit zwei klar getrennten Strichen (sonst läse man ein Achtel)."""
    for r in ("Up", "Down"):
        G["smufl::flag8th" + r] = [a for a in G["smufl::flag8th" + r] if zwei(a) <= .15]
        G["smufl::flag16th" + r] = []
    doppelt(G, random.Random(5), 1000)
    for r in ("Up", "Down"):
        G["smufl::flag16th" + r] = [a for a in G["smufl::flag16th" + r] if zwei(a) > .6]
        assert len(G["smufl::flag16th" + r]) >= MIN


def hand(quelle):
    """Trägt Bruckner als weiteres Buch in den Zeichensatz ein -> Name der Hand"""
    b = "bruckner_" + quelle
    G = {k: v for k, v in pickle.loads((OUT / f"zeichen_{quelle}.pkl").read_bytes()).items() if len(v) >= MIN}
    G["smufl::stem"] = [a for a in G["smufl::stem"] if lueckenlos(a)]
    faehnchen(G)
    if quelle == "awnmushs19478":
        for l, weg in OHNE.items():
            G["smufl::" + l] = [a for i, a in enumerate(G["smufl::" + l]) if i not in weg]
        G["smufl::noteheadWhole"] = [a for i, a in enumerate(G["smufl::noteheadWhole"]) if i not in HOHL_OHNE]
    for s in SCHLUESSEL:            # selten in Partituren: aus allen großen A-Wn-Quellen, von Hand ausgewählt
        G.pop(s, None)
    if (OUT / "schluessel.pkl").exists():
        G.update(pickle.loads((OUT / "schluessel.pkl").read_bytes()))
    fremd = R.G["repo"].fuer("omni:" + R.G["repo"].buecher[0])[0].glyphs_index.glyphs_by_label
    for z in (2, 3, 4, 5, 6, 7, 8):       # Taktziffern fremder Schreiber, ohne die unleserlichen
        G[f"smufl::timeSig{z}"] = [a for i, a in enumerate(fremd[f"smufl::timeSig{z}"]) if i not in ZIFFERN_OHNE.get(z, ())]
    R.G["repo"].omni[b] = G
    V.Hand("omni:x", random.Random(0), 1)                      # lädt die Messwerte
    V.Hand.DATEN["omni"][0][b] = json.loads((OUT / f"varianz_{quelle}.json").read_text())
    return "omni:" + b


def papier(dom, rng):
    """Struktur der vorhandenen Papiere, Farbe der echten Seiten."""
    mache, ziel = V.paper_maker(R.G["assets"], dom, rng), np.array(PAPIER) + rng.uniform(-10, 8) + np.array([rng.uniform(-8, 6), 0, rng.uniform(-3, 4)])

    def m(w, h):
        g = cv2.cvtColor(mache(w, h), cv2.COLOR_BGR2GRAY).astype(np.float32)          # nur hell und dunkel, die Farbe kommt von Bruckner
        g -= cv2.resize(cv2.blur(cv2.resize(g, None, fx=.1, fy=.1), (61, 61)), g.shape[::-1]) * .7 + g.mean() * .3
        return np.clip(g[..., None] * .8 + ziel, 0, 255).astype(np.uint8)
    return m


def einrichten(quelle):
    """Nach R.start: Hand, passende Papiere und steilere Balken in Verovio -> (Name der Hand, Papiernummern)"""
    h, hell = hand(quelle), []
    for j in range(len(V.MzkPaperStyleDomain(R.G["assets"], random.Random(0)).all_patches)):          # nur warme helle Töne
        dom = V.MzkPaperStyleDomain(R.G["assets"], random.Random(0))
        dom.current_patch = dom.all_patches[j]
        f = V.paper_maker(R.G["assets"], dom, random.Random(0))(300, 300).reshape(-1, 3).mean(0)
        if j not in R.PAPIER_OHNE and f[2] - f[0] > 12 and f.mean() > 165:
            hell.append(j)
    assert hell
    import verovio
    tk = verovio.toolkit

    class Steil:                   # Verovio deckelt Balken sonst bei 10 Grad
        def __init__(s): s.t = tk()
        def setOptions(s, o): return s.t.setOptions(o | {"beamMaxSlope": 20})
        def __getattr__(s, n): return getattr(s.t, n)
    verovio.toolkit = Steil
    return h, hell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aus", type=Path)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--quelle", default="awnmushs19478")
    ap.add_argument("--pool", default="capella_v2")
    a = ap.parse_args()
    P = pfad("POOLS") / a.pool
    a.aus.mkdir(parents=True, exist_ok=True)
    R.start(P, "-")
    h, hell = einrichten(a.quelle)
    print("Papiere", hell)
    L = {Path(z["bild"]).stem for z in map(json.loads, open(P / "liste.jsonl", encoding="utf-8"))}
    K = [k for k in json.loads((P / "kandidaten.json").read_text(encoding="utf-8")) if k["name"] in L and 3 <= k["eintrag"]["zeilen"] <= 9]
    for k in random.Random(7).sample(K, a.n):
        rng = random.Random(k["name"])
        svg = R.satz(k, rng, 1)
        dom = V.MzkPaperStyleDomain(R.G["assets"], rng)
        dom.current_patch = dom.all_patches[rng.choice(hell)]
        img, _, skipped, fremd, ist = V.render_page(svg, R.G["repo"], h, papier(dom, rng), rng, R.G["bboxes"], k["system"], rng.uniform(.8, 1.2), STIL)
        g = R.pruefe(k["soll"], ist, skipped)
        cv2.imwrite(str(a.aus / f"{k['name']}.jpg"), img, [1, 90])
        print(k["name"], img.shape[1::-1], g or "ok", "fremd:", dict(Counter({x.split("::")[-1]: n for x, n in fremd.items()})), flush=True)


if __name__ == "__main__":
    main()
