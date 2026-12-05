"""Zweiter Zeichensatz: historische Hände aus UFAL.OmniOMR (MusiCorpus v1.0), nur handschriftliche Seiten des Trainings-Splits.
Braucht nur den Datensatz: seinen Ort als OMNIOMR in pfade_lokal.json oder als Umgebungsvariable angeben.

    .venv/bin/python prototype/zeichensatz_omniomr.py          -> out/zeichensatz_omniomr.pkl, out/varianz_omniomr.json
    .venv/bin/python prototype/zeichensatz_omniomr.py balken    -> nur die Balken im vorhandenen .pkl erneuern
    .venv/bin/python prototype/zeichensatz_omniomr.py bogen     -> out/zeichensatz_omniomr.jpg
Ein Buch ist eine Schreiberhand. Alle Ausschnitte sind auf 28,75 px je Linienzwischenraum gebracht (wie MUSCIMA++).
"""
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from pfade import pfad

OUT = Path(__file__).parent / "out"
MC = pfad("OMNIOMR")
# Diese Trainingsseite fehlte in der Liste, aus der die Pools entstanden. Ohne sie enthält ein Neubau dieselben Zeichen wie der verwendete Zeichensatz.
OHNE = {"dd8e642f-ff62-4b2a-b5a9-640fca0b3a52_a16d5506-7c0d-4057-86e9-0f75af120fc1"}
SRC_SP, MM = 28.75, 300 / 25.4
MITTE = {"noteheadBlack": "noteheadBlack", "noteheadHalf": "noteheadWhole", "noteheadWhole": "noteheadWhole", "cClef": "cClef",
         "augmentationDot": "augmentationDot", "articStaccatoAbove": "articStaccatoBelow", "articStaccatoBelow": "articStaccatoBelow",
         **{f"timeSig{d}": f"timeSig{d}" for d in range(10)}, "timeSigCommon": "timeSigCommon",
         "articAccentAbove": "articAccentAbove", "articAccentBelow": "articAccentAbove", "ornamentTrill": "ornamentTrill",
         "dynamicPiano": "dynamicPiano", "dynamicForte": "dynamicForte", "dynamicMezzo": "dynamicMezzo"}
AM_KOPF = ("accidentalSharp", "accidentalFlat", "accidentalNatural", "accidentalDoubleSharp")
AN_LINIE = {"gClef": 3, "fClef": 1, "restWhole": 1, "restHalf": 2, "restQuarter": 2, "rest8th": 2, "rest16th": 2}   # Linie von oben, ab 0
FAHNEN = ("flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown")
STRICHE = {"stem": "smufl::stem", "beam": "smashcima::beam", "legerLine": "smashcima::legerLine", "brace": "smufl::brace"}
# grobe Größen in Zwischenräumen (Höhe von, bis; Breite von, bis), gegen Fehlmarkierungen
GROESSE = {"noteheadBlack": (.45, 1.5, .5, 1.9), "noteheadWhole": (.5, 1.6, .6, 2.1), "accidentalSharp": (1.2, 3.8, .6, 2.2),
           "accidentalFlat": (1.0, 3.4, .4, 1.6), "accidentalNatural": (1.2, 4.2, .3, 1.5), "gClef": (3.5, 9, 1.2, 4.5), "fClef": (1.8, 5, 1.2, 4.2),
           "augmentationDot": (.12, .6, .12, .7), "articStaccatoBelow": (.12, .6, .12, .7), "restQuarter": (1.1, 4, .4, 2), "rest8th": (.8, 3.2, .4, 2),
           "rest16th": (1, 4, .5, 2.4), "restWhole": (.2, 1.1, .6, 2.6), "restHalf": (.2, 1.2, .6, 2.6)}


# am Bild gesichtet: zerrissen oder falsch markiert (Buch, Zeichen, Nummern)
KAPUTT = {("e1543", "smufl::timeSig3"): (0, 1), ("7a040274", "smufl::timeSig3"): (0,), ("f0eb", "smufl::articAccentAbove"): (27, 28)}
# eigenwillige Form, die nur ihr eigener Schreiber bekommt: breiter Schnörkel als 4, stellte fast die Hälfte aller historischen Vieren
NUR_EIGEN = {("f0eb", "smufl::timeSig4")}


# Markierung, nicht Tinte: die Tinte ist rund .1 dünner. Bis V2 stand hier .55, das verwarf 38 % der Balken, und zwar die dicken.
BALKEN_MAX = .85


class Ausschnitt:
    """Verhält sich wie PackedGlyph/PackedLineGlyph aus Smashcima, soweit der Prototyp es braucht."""

    def __init__(self, alpha, ursprung, p=None, q=None):
        self.png, self.o, self.p, self.q = cv2.imencode(".png", alpha)[1], ursprung, p, q

    def unpack(self):
        a = cv2.imdecode(self.png, cv2.IMREAD_GRAYSCALE)
        s = NS(bitmap=np.dstack([np.zeros((*a.shape, 3), np.uint8), a]), pixel_height=a.shape[0], pixel_width=a.shape[1],
               bitmap_origin=NS(x=self.o[0], y=self.o[1]), transform=NS(matrix=np.array([[1., 0, 0], [0, 1, 0]])))
        mm = lambda t: NS(point=NS(x=(t[0] - self.o[0] * a.shape[1]) / MM, y=(t[1] - self.o[1] * a.shape[0]) / MM))  # noqa: E731
        return NS(sprites=[s], start_point=self.p and mm(self.p), end_point=self.q and mm(self.q))


class Striche:
    def __init__(self, v):
        self.v = sorted(v, key=lambda a: math.dist(a.p, a.q))
        self.l = [math.dist(a.p, a.q) / MM for a in self.v]

    def pick_line(self, laenge, rng):
        k, n = int(np.searchsorted(self.l, laenge)), max(len(self.v) // 10, 3)
        a = max(0, min(k - n // 2, len(self.v) - n))
        return self.v[rng.randrange(a, min(a + n, len(self.v)))]


class Zeichensatz:
    """Beide Zeichensätze zusammen. Schreiber 'mpp:NN' oder 'omni:BUCH'. Fehlt einem Buch ein Zeichen, kommt es aus einem anderen
    historischen Buch, erst wenn es dort zu selten ist, aus MUSCIMA++."""

    def __init__(self, mpp):
        d = pickle.loads((OUT / "zeichensatz_omniomr.pkl").read_bytes())
        for (b, k), nr in KAPUTT.items():
            b, = [x for x in d if x.startswith(b)]
            d[b][k] = [a for i, a in enumerate(d[b][k]) if i not in nr]
        self.mpp, self.omni = mpp, d
        self.buecher = sorted(b for b, g in d.items() if len(g.get("smufl::noteheadBlack", [])) >= 60 and len(g.get("smufl::stem", [])) >= 40)
        pool = defaultdict(list)
        for b, g in d.items():
            for k, v in g.items():
                if not any(b.startswith(x) and k == y for x, y in NUR_EIGEN):
                    pool[k] += v
        self.pool = {k: v for k, v in pool.items() if len(v) >= 12 and k != "smufl::cClef"}     # seltenere Zeichen kommen aus MUSCIMA++
        self.striche = {}

    def fuer(self, schreiber):
        if schreiber.startswith("mpp:"):
            return self.mpp, schreiber[4:]
        b, strich = schreiber[5:], set(STRICHE.values()) | {"smashcima::beamHook"}
        eigen = {k: v for k, v in self.omni[b].items() if len(v) >= (12 if k in strich else 3)}
        G, L = dict(self.mpp.glyphs_index.glyphs_by_label), dict(self.mpp.line_glyphs_index.glyphs_by_label)
        G.update({k: v for k, v in self.pool.items() if k not in strich})
        for k, v in self.pool.items():
            if k in strich:
                self.striche.setdefault((None, k), Striche(v))
                L[k] = self.striche[None, k]
        gs = {(k, b): v for k, v in eigen.items() if k not in strich}
        ls = {(k, b): self.striche.setdefault((b, k), Striche(v)) for k, v in eigen.items() if k in strich}
        return NS(glyphs_index=NS(glyphs_by_label=G, glyphs_by_label_and_style=gs),
                  line_glyphs_index=NS(glyphs_by_label=L, glyphs_by_label_and_style=ls)), b


def ganz(t, c):
    """Ist der Ausschnitt heil? Größtes Stück muss fast alles enthalten, hohle Köpfe brauchen ein Loch."""
    soll = {"noteheadBlack": .95, "noteheadHalf": .95, "noteheadWhole": .95, "stem": .92, "beam": .92, "legerLine": .9, "fClef": .6}.get(
        c, .85 if c.startswith(("accidental", "rest", "flag", "gClef", "timeSig")) else .5)
    n, _, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=8)
    if n < 2 or st[1:, 4].max() < soll * t.sum():
        return False
    if c in ("noteheadHalf", "noteheadWhole"):
        k, _, st, _ = cv2.connectedComponentsWithStats((~np.pad(t, 1)).astype(np.uint8), connectivity=4)
        return k > 2 and np.sort(st[1:, 4])[-2] >= .04 * t.size
    return True


def seite(sid):
    from mung.io import read_nodes_from_file
    import varianz_messen as VM
    N = read_nodes_from_file(str(MC / sid / "transcription.mung"))
    img = cv2.cvtColor(cv2.imread(str(MC / sid / "image.jpg")), cv2.COLOR_BGR2LAB)[..., 0]
    hell = cv2.bilateralFilter(img, 5, 25, 25)
    by = {n.id: n for n in N}
    nach = lambda n, *c: [by[i] for i in n.outlinks if i in by and by[i].class_name in c]  # noqa: E731
    staffs = []
    for st in (n for n in N if n.class_name == "staff"):
        ls = sorted((n for n in nach(st, "staffLine")), key=lambda n: n.top + n.height / 2)
        if len(ls) == 5:
            staffs.append((st, ls, ((ls[4].top + ls[4].height / 2) - (ls[0].top + ls[0].height / 2)) / 4))
    if not staffs:
        return sid, {}, {}, "keine Notenzeilen mit fünf Linien"
    S = float(np.median([s for *_, s in staffs]))
    f = SRC_SP / S
    linien = np.zeros(img.shape, bool)
    for _, ls, _ in staffs:
        for l in ls:
            if l.mask is not None:
                linien[l.top:l.bottom, l.left:l.right] |= l.mask.astype(bool)

    def linie_y(x, y, k):
        near = [(abs((ls[0].top + ls[4].bottom) / 2 - y), ls) for st, ls, _ in staffs if ls[0].left - S <= x <= ls[0].right + S]
        if not near:
            return None
        d, ls = min(near, key=lambda t: t[0])
        if d > 4 * S:
            return None
        l = ls[k]
        sp = l.mask[:, min(max(int(x - l.left), 0), l.mask.shape[1] - 1)] if l.mask is not None else []
        return l.top + np.nonzero(sp)[0].mean() if np.any(sp) else l.top + l.height / 2

    def alpha(n):
        """Tinte unter der Markierung; Notenlinien bleiben nur dort, wo das Zeichen selbst sie kreuzt."""
        a = hell[n.top:n.bottom, n.left:n.right]
        if a.size == 0 or n.mask is None or a.shape != n.mask.shape:
            return None
        m = n.mask.astype(bool)
        pad = 12
        u = hell[max(n.top - pad, 0):n.bottom + pad, max(n.left - pad, 0):n.right + pad]
        t, _ = cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tinte = (a <= t) & m
        if tinte.sum() < .35 * m.sum():          # blasse Tinte: der Markierung vertrauen
            tinte = m
        li = linien[n.top:n.bottom, n.left:n.right]
        if li.any() and n.class_name not in ("legerLine", "beam"):
            ober = np.zeros_like(tinte)          # Linienpixel nur behalten, wenn direkt darüber oder darunter Tinte des Zeichens liegt
            frei = tinte & ~li
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * max(int(.22 * S), 2) + 1))
            ober = cv2.dilate(frei.astype(np.uint8), k).astype(bool) & li & m
            tinte = frei | ober
        # kleine Lücken schließen (Notenlinie, blasse Stelle), aber nur innerhalb der Markierung
        lang = max(int((.5 if n.class_name == "stem" else .2) * S), 3)
        for k in ((1, lang), (3, 3)):
            tinte = cv2.morphologyEx(np.pad(tinte.astype(np.uint8), lang), cv2.MORPH_CLOSE, np.ones(k[::-1], np.uint8))[lang:-lang, lang:-lang].astype(bool) & m
        if not tinte.any() or not ganz(tinte, n.class_name):
            return None
        g = cv2.resize(tinte.astype(np.float32) * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        return np.clip(g, 0, 255).astype(np.uint8)
    G = defaultdict(list)

    def ab(label, n, ux, uy, p=None, q=None):
        h, b = n.height / S, n.width / S
        g = GROESSE.get(label.split("::")[-1])
        if g and not (g[0] <= h <= g[1] and g[2] <= b <= g[3]):
            return
        a = alpha(n)
        if a is not None and min(a.shape) >= 2:
            fx, fy = a.shape[1] / n.width, a.shape[0] / n.height
            G[label].append(Ausschnitt(a, (ux, uy), p and (p[0] * fx, p[1] * fy), q and (q[0] * fx, q[1] * fy)))
    kopf_von = defaultdict(list)
    for h in (n for n in N if n.class_name.startswith("notehead")):
        for i in h.outlinks:
            kopf_von[i].append(h)
    for n in N:
        c, cx, cy = n.class_name, n.left + n.width / 2, n.top + n.height / 2
        if c in MITTE:
            if not (c.startswith("notehead") and n.height < .45 * S):
                ab("smufl::" + MITTE[c], n, .5, .5)
        elif c in AM_KOPF and kopf_von.get(n.id):
            h = min(kopf_von[n.id], key=lambda h: h.left)
            uy = (h.top + h.height / 2 - n.top) / n.height
            if .15 < uy < .95:
                ab("smufl::" + c, n, .5, uy)
        elif c in AN_LINIE:
            y = linie_y(cx, cy, AN_LINIE[c])
            if y is not None and -.35 < (y - n.top) / n.height < 1.35:
                ab("smufl::" + c, n, .5, (y - n.top) / n.height)
        elif c in FAHNEN and kopf_von.get(n.id):
            st = [s for h in kopf_von[n.id] for s in nach(h, "stem")]
            if st:
                s = max(st, key=lambda s: s.height)
                up = c.endswith("Up")
                y = s.top if up else s.bottom
                xx = np.nonzero(s.mask[0 if up else -1])[0] if s.mask is not None else []
                x = s.left + (xx.mean() if len(xx) else s.width / 2)
                ux, uy = (x - n.left) / n.width, (y - n.top) / n.height
                if -.4 < ux < .6 and -.5 < uy < 1.5 and .5 < n.height / S < 4:
                    ab("smufl::" + c, n, ux, uy)
        elif c in STRICHE and n.mask is not None and n.mask.any():
            yy, xx = np.nonzero(n.mask)
            if c in ("stem", "brace"):
                if n.height < 1.2 * S or (c == "stem" and n.width > 1.3 * S):
                    continue
                r = np.polyfit(yy, xx, 1)
                p, q = (np.polyval(r, 0), 0.0), (np.polyval(r, n.height - 1), n.height - 1.0)
            else:
                dick = n.mask.sum() / max(n.mask.any(0).sum(), 1) / S
                if n.width < .4 * S or (c == "legerLine" and (n.height > .7 * S or dick > .2)) or (c == "beam" and dick > BALKEN_MAX):
                    continue
                r = np.polyfit(xx, yy, 1)
                p, q = (0.0, np.polyval(r, 0)), (n.width - 1.0, np.polyval(r, n.width - 1))
            p, q = tuple(map(float, p)), tuple(map(float, q))
            label = "smashcima::beamHook" if c == "beam" and n.width < 1.5 * S else STRICHE[c]
            ab(label, n, .5, .5, p, q)
    namen = {"noteheadBlack": "notehead-full", "noteheadHalf": "notehead-empty", "staffLine": "staff_line", "staffSpace": "staff_space",
             "augmentationDot": "duration-dot", "accidentalSharp": "sharp", "accidentalFlat": "flat", "accidentalNatural": "natural",
             "flag8thUp": "8th_flag", "flag8thDown": "8th_flag", "flag16thUp": "16th_flag", "flag16thDown": "16th_flag", "barlineSingle": "thin_barline"}
    O = [NS(clsname=namen.get(n.class_name, n.class_name), objid=n.id, outlinks=n.outlinks, inlinks=n.inlinks, mask=n.mask, top=n.top, left=n.left,
            height=n.height, width=n.width) for n in N if n.mask is not None and n.mask.any() or n.class_name == "staff"]
    try:
        stat = VM.messen(O)
    except Exception as e:  # noqa: BLE001
        stat = {}
        return sid, dict(G), stat, f"Messung: {type(e).__name__} {e}"
    return sid, dict(G), stat, None


def trainingsseiten():
    """Handschriftliche Seiten des Trainings-Splits, den der Datensatz selbst mitliefert (kein Buch in mehreren Splits), sortiert."""
    seiten = sorted(set(json.loads((MC / "splits.book-consistent.json").read_text())["train"]) - OHNE)
    return [s for s in seiten if json.loads((MC / s / "metadata.json").read_text())["production"] == "handwritten"]


def bauen():
    """Seiten in fester Reihenfolge: KAPUTT zählt die Zeichen eines Buchs in ihrer Reihenfolge, und der Renderer wählt nach Nummer."""
    hand = trainingsseiten()
    print("handschriftliche Trainingsseiten", len(hand))
    D, V, info = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), {}
    with mp.Pool(6) as p:
        for sid, g, st, f in p.imap(seite, hand):
            b = sid.split("_")[0]
            m = json.loads((MC / sid / "metadata.json").read_text())
            info.setdefault(b, dict(datum=m["date"], schreiber=m["scribal_data"], titel=m["title_description"], seiten=0))["seiten"] += 1
            if f:
                print(sid, f)
            for k, v in g.items():
                D[b][k] += v
            for k, v in st.items():
                V[b][k] += v
    OUT.mkdir(exist_ok=True)
    (OUT / "zeichensatz_omniomr.pkl").write_bytes(pickle.dumps({b: dict(g) for b, g in D.items()}))
    (OUT / "varianz_omniomr.json").write_text(json.dumps(V))
    (OUT / "zeichensatz_omniomr_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    for b, g in sorted(D.items(), key=lambda t: -sum(map(len, t[1].values()))):
        print(b[:8], info[b]["datum"], info[b]["seiten"], "Seiten", sum(map(len, g.values())), "Zeichen, Köpfe", len(g.get("smufl::noteheadBlack", [])), "Hälse", len(g.get("smufl::stem", [])))
    print("gesamt je Klasse:", Counter({k: sum(len(g.get(k, [])) for g in D.values()) for k in {k for g in D.values() for k in g}}).most_common())


def balken():
    """Nur die Balken im fertigen Zeichensatz erneuern. Alles andere bleibt, denn KAPUTT zählt die Zeichen in ihrer Reihenfolge."""
    D = pickle.loads((OUT / "zeichensatz_omniomr.pkl").read_bytes())
    hand = trainingsseiten()
    neu = defaultdict(lambda: defaultdict(list))
    with mp.Pool(10) as p:
        for sid, g, _, _ in p.imap(seite, hand):
            for k in ("smashcima::beam", "smashcima::beamHook"):
                neu[sid.split("_")[0]][k] += g.get(k, [])
    for b, g in neu.items():
        for k, v in g.items():
            print(b[:8], k, len(D[b].get(k, [])), "->", len(v))
            D[b][k] = v
    (OUT / "zeichensatz_omniomr.pkl").write_bytes(pickle.dumps(D))


def bogen():
    D, info = pickle.loads((OUT / "zeichensatz_omniomr.pkl").read_bytes()), json.loads((OUT / "zeichensatz_omniomr_info.json").read_text())
    L = ["gClef", "fClef", "noteheadBlack", "noteheadBlack", "noteheadBlack", "noteheadWhole", "accidentalSharp", "accidentalFlat", "accidentalNatural",
         "restQuarter", "restQuarter", "rest8th", "rest8th", "flag8thUp", "flag8thDown", "timeSig4", "restWhole"]
    rng, Z = random.Random(1), []
    for b in sorted(D, key=lambda b: str(info[b]["datum"])):
        r = np.full((190, 90 * (len(L) + 4) + 150, 3), 255, np.uint8)
        cv2.putText(r, f"{info[b]['datum']}", (4, 80), 0, .55, (0, 0, 200), 1)
        cv2.putText(r, b[:8], (4, 105), 0, .5, (90, 90, 90), 1)
        for i, l in enumerate(L + ["stem", "stem", "beam", "beam"]):
            v = D[b].get(("smashcima::" if l == "beam" else "smufl::") + l)
            if v:
                a = rng.choice(v).unpack().sprites[0].bitmap[..., 3][:180, :88]
                y0, x0 = (190 - a.shape[0]) // 2, 150 + i * 90
                r[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = (255 - a)[..., None]
        Z.append(r)
    cv2.imwrite(str(OUT / "zeichensatz_omniomr.jpg"), np.vstack(Z), [1, 88])


if __name__ == "__main__":
    import zeichensatz_omniomr as Z      # damit Pickle die Klasse unter dem Modulnamen ablegt
    {"bogen": Z.bogen, "balken": Z.balken}.get("".join(sys.argv[1:]), Z.bauen)()
