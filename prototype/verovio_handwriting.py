"""WEGWERF-PROTOTYP: Verovio liefert die Positionen, MUSCIMA++ die Handschrift.

    .venv/bin/python prototype/verovio_handwriting.py IN.musicxml OUTDIR [--seed N] [--writer W]

W ist ein Schreiber aus MUSCIMA++ (ohne Angabe ein zufälliger) oder omni:BUCH für eine historische Hand; vom Namen des Buchs
genügt der Anfang. Schreibt je Seite <stem>_hand_N.png, <stem>_print_N.svg, <stem>_check_N.jpg sowie
<stem>_gt.musicxml: die Quelle ohne alles, was nicht gezeichnet wird.
"""
import argparse
import json
import math
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import verovio

from smashcima.assets.AssetRepository import AssetRepository
from smashcima.assets.glyphs.muscima_pp.MuscimaPPGlyphs import MuscimaPPGlyphs
from smashcima.geometry import Rectangle
from smashcima.scene import AffineSpace, Sprite
from smashcima.synthesis import MzkPaperStyleDomain, MzkQuiltingPaperSynthesizer

SP = 180.0         # Linienzwischenraum in Verovio-Einheiten
PX_SP = 24.0       # Linienzwischenraum im Ergebnis (px)
SRC_SP = 28.75     # Linienzwischenraum in MUSCIMA++ (px, 300 DPI)
K = PX_SP / SP     # Verovio-Einheit -> px
MAX_STRICH = 20000  # px; längere Striche sind Fehler im Satz und würden den Speicher füllen
MM = 300 / 25.4    # mm -> px der Quellglyphen

# SMuFL-Codepoint -> (Label, x-Ausrichtung): "c" = Mitte des Druckzeichens, "o" = Ursprung
GLYPHS = {
    "E0A4": ("smufl::noteheadBlack", "c"), "E0A3": ("smufl::noteheadWhole", "c"),
    "E0A2": ("smufl::noteheadWhole", "c"),
    "E260": ("smufl::accidentalFlat", "c"), "E261": ("smufl::accidentalNatural", "c"),
    "E262": ("smufl::accidentalSharp", "c"), "E263": ("smufl::accidentalDoubleSharp", "c"),
    "E050": ("smufl::gClef", "c"), "E062": ("smufl::fClef", "c"), "E05C": ("smufl::cClef", "c"),
    "E4E3": ("smufl::restWhole", "c"), "E4E4": ("smufl::restHalf", "c"),
    "E4E5": ("smufl::restQuarter", "c"), "E4E6": ("smufl::rest8th", "c"),
    "E4E7": ("smufl::rest16th", "c"),
    "E240": ("smufl::flag8thUp", "o"), "E241": ("smufl::flag8thDown", "o"),
    "E242": ("smufl::flag16thUp", "o"), "E243": ("smufl::flag16thDown", "o"),
    "E4A2": ("smufl::articStaccatoBelow", "c"), "E4A3": ("smufl::articStaccatoBelow", "c"),
    "E08A": ("smufl::timeSigCommon", "c"),
    **{f"E08{d}": (f"smufl::timeSig{d}", "c") for d in (2, 3, 4, 5, 6, 7, 8)},
}


ARTIK = {"E4A0": "accent", "E4A1": "accent", "E4A2": "staccato", "E4A3": "staccato", "E4A4": "tenuto", "E4A5": "tenuto",
         "E4A6": "staccatissimo", "E4A7": "staccatissimo", "E4A8": "staccatissimo", "E4A9": "staccatissimo",
         "E4AC": "strong-accent", "E4AD": "strong-accent", "E4C0": "fermata", "E4C1": "fermata"}
OHNE_ZIEL = {"E610", "E612", "E613", "E614", "E5E5", "ED40", "E4CE"}    # Bogenstrich, Flageolett, Finger, Atem: nicht im LMX-Ziel
HALB = {"E260": .41, "E261": .34, "E262": .5, "E263": .5}     # halbe Breite der gedruckten Vorzeichen in Zwischenräumen
KLEIN = {"E07A": "smufl::gClef", "E07B": "smufl::cClef", "E07C": "smufl::fClef"}    # Schlüsselwechsel
GLYPHS.update({k: (v, "c") for k, v in KLEIN.items()})


def filter_musicxml(path: Path, worte=False):
    """Entfernt, was der Prototyp nicht zeichnet. Das Ergebnis ist zugleich die GT. worte: Dynamik und Vortragsworte bleiben (worte.py)."""
    root = ET.parse(path).getroot()
    removed = Counter()

    def prune(parent):
        for child in list(parent):
            drop = child.tag in ("lyric", "credit", "harmony", "figured-bass", "work", "movement-title")
            if child.tag == "direction":
                drop = child.find("direction-type/wedge") is None
                if worte and drop:
                    for d in child.findall("direction-type"):              # Verovio soll nur Platz für das lassen, was auch gezeichnet wird
                        for e in list(d):
                            if e.tag not in ("dynamics", "words") or e.tag == "words" and not worte(e.text or ""):
                                d.remove(e)
                        if not len(d):
                            child.remove(d)
                    drop = child.find("direction-type") is None
            if drop:
                name = child.tag
                if name == "direction":
                    name += ":" + ",".join(sorted({t.tag for d in child.findall("direction-type") for t in d}))
                removed[name] += 1
                parent.remove(child)
            else:
                prune(child)
    prune(root)
    return ET.tostring(root, encoding="unicode"), removed


def load_bboxes() -> dict:
    """Maße der Druckzeichen: Mitte in x, in Font-Einheiten (1000 pro Geviert)."""
    data = Path(verovio.__file__).parent / "data" / "Leipzig.xml"
    return {g.get("c"): float(g.get("x")) + float(g.get("w")) / 2
            for g in ET.parse(data).getroot().iter("g")}


def clip(v, m):
    return max(-m, min(m, v))


class Warp:
    """Verformung des Systems. Linien und Noten wandern gemeinsam, deshalb bleibt jede Tonhöhe erhalten.
    Drei Anteile: glatte Wellen; Spalten (Abstände folgen nicht streng den Notenwerten, Takte sind ungleich breit);
    Zeilen (jede Notenzeile hat eigene Höhe, Neigung und Drift, die Stimmen stehen nicht genau untereinander)."""

    def __init__(self, rng, m=1.0, spalten=(), taktstriche=(), zeilen=()):
        self.y = [(rng.uniform(0.05, 0.16) * SP * m, rng.uniform(40, 130) * SP, rng.uniform(80, 200) * SP,
                   rng.uniform(0, 6.3)) for _ in range(5)]
        self.xs, self.xd = self._spalten(rng, m, sorted(spalten), sorted(taktstriche))
        self.zy = np.array(sorted(zeilen) or [0.0])
        self.z = [(clip(rng.gauss(0, .22 * m), .6) * SP, clip(rng.gauss(0, .0035 * m), .009),
                   [(rng.uniform(.004, .011) * wl * m, wl, rng.uniform(0, 6.3)) for wl in (rng.uniform(12, 22) * SP, rng.uniform(22, 60) * SP)])
                  for _ in self.zy]

    @staticmethod
    def _spalten(rng, m, sp, ta):
        """Stützstellen x -> Verschiebung. Die Umgebung einer Spalte (Vorzeichen, Punkte) wandert starr mit."""
        alle = sorted([(x, 0) for x in sp] + [(x, 1) for x in ta])
        c = []
        for x, art in alle:
            if not c or x - c[-1][0] > .8 * SP:
                c.append((x, art))
        if len(c) < 4:
            return np.array([0.0, 1.0]), np.array([0.0, 0.0])
        x = np.array([v for v, _ in c])
        g = np.diff(x)
        hoch, mittel = rng.uniform(.55, 1.0), np.median(g)          # Gewohnheit: wie stark zählt der Notenwert?
        n = mittel * (g / mittel) ** hoch
        takt = 1.0
        for k in range(len(n)):
            if c[k][1] or k == 0:
                takt = math.exp(clip(rng.gauss(0, .16 * m), .35))
            n[k] *= takt * math.exp(clip(rng.gauss(0, .09 * m), .25))
        if rng.random() < .35:                                       # am Zeilenende wird es eng
            k = int(len(n) * rng.uniform(.7, .85))
            n[k:] *= rng.uniform(.7, .9)
        n *= g.sum() / n.sum()
        n = np.maximum(n, np.maximum(.72 * g, np.minimum(g, 1.45 * SP)))
        neu = x[0] + np.r_[0, np.cumsum(n)]
        xs, xd = [x[0] - 10 * SP], [0.0]
        for k in range(len(x)):
            li = min(1.7 * SP, .42 * g[k - 1]) if k else 1.7 * SP
            re_ = min(1.2 * SP, .42 * g[k]) if k < len(g) else 2 * SP
            xs += [x[k] - li, x[k] + re_]
            xd += [neu[k] - x[k]] * 2
        return np.array(xs), np.array(xd)

    @staticmethod
    def _f(waves, x, y):
        return sum(a * math.sin(2 * math.pi * (x / lx + y / ly) + p) for a, lx, ly, p in waves)

    def __call__(self, x, y):
        x2 = x + float(np.interp(x, self.xs, self.xd))
        dz = [(a + b * (x2 - 60 * SP), sum(h * math.sin(2 * math.pi * x2 / wl + p) for h, wl, p in w)) for a, b, w in self.z]
        dy, drift = (float(np.interp(y, self.zy, [d[k] for d in dz])) for k in (0, 1))
        return (x2 + drift) * K, (y + dy + self._f(self.y, x2, y)) * K


class Hand:
    """Gewohnheiten eines Schreibers, gemessen an MUSCIMA++ (varianz_messen.py): je Größe Median und Streuung."""
    DATEN = None

    def __init__(self, schreiber, rng, m):
        if Hand.DATEN is None:
            Hand.DATEN = {}
            for art, datei in (("mpp", "varianz_echt.json"), ("omni", "varianz_omniomr.json")):
                p = Path(__file__).parent / "out" / datei
                if art == "omni" and not p.exists():      # historische Hände gibt es erst nach zeichensatz_omniomr.py
                    continue
                d, alle = json.loads(p.read_text()), {}
                for w in d.values():
                    for k, v in w.items():
                        alle.setdefault(k, []).extend(v)
                Hand.DATEN[art] = d, alle
        art, w = schreiber.split(":") if ":" in schreiber else ("mpp", schreiber)
        d, self.alle = Hand.DATEN[art]
        self.eigen, self.rng, self.m = d.get(f"{int(w):02d}" if art == "mpp" else w, {}), rng, m

    def mitte(self, k):
        v = self.eigen.get(k, [])
        return float(np.median(v if len(v) >= 8 else self.alle[k]))

    def __call__(self, k, lo, hi):
        v = self.eigen.get(k, [])
        v = v if len(v) >= 8 else self.alle[k]
        sd = (np.percentile(v, 84) - np.percentile(v, 16)) / 2
        return min(max(self.rng.gauss(float(np.median(v)), float(sd) * self.m), lo), hi)


class Pen:
    """Zeichnet echte Ausschnitte eines Schreibers und freie Federstriche."""

    def __init__(self, shape, repo, writer, rng, feder=1.0):
        self.feder = feder
        self.ink = np.zeros(shape, np.float32)
        self.gi, self.li = repo.glyphs_index, repo.line_glyphs_index
        self.writer, self.rng = writer, rng
        self.stats = {}
        self.foreign = Counter()

    def _blend(self, alpha, M):
        h, w = alpha.shape
        c = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], float)
        x0, y0 = np.floor(c.min(1)).astype(int) - 2
        x1, y1 = np.ceil(c.max(1)).astype(int) + 2
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.ink.shape[1]), min(y1, self.ink.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        M = M.copy()
        M[:, 2] -= (x0, y0)
        patch = cv2.warpAffine(alpha, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        roi = self.ink[y0:y1, x0:x1]
        np.maximum(roi, patch, out=roi)

    @staticmethod
    def _alpha(sprite):
        a = np.pad(sprite.bitmap[..., 3].astype(np.float32) / 255, 2)
        return cv2.GaussianBlur(a, (0, 0), 0.7)

    def _typical(self, label):
        """Median von Höhe und Ursprung, um falsch segmentierte Ausschnitte zu meiden."""
        if label not in self.stats:
            gs = self.gi.glyphs_by_label_and_style.get((label, self.writer), [])
            gs = gs if len(gs) >= 12 else self.gi.glyphs_by_label[label]
            s = [g.unpack().sprites[0] for g in random.Random(0).sample(gs, min(80, len(gs)))]
            self.stats[label] = (np.median([x.pixel_height for x in s]), np.median([x.bitmap_origin.y for x in s]))
        return self.stats[label]

    def glyph(self, label, x, y, scale=1.0, side=0, max_w=None, max_h=None):
        """side: 0 = x ist die Mitte, +1/-1 = x ist der rechte/linke Rand des Zeichens"""
        pool = self.gi.glyphs_by_label_and_style.get((label, self.writer))
        if not pool:
            pool = self.gi.glyphs_by_label[label]
            self.foreign[label] += 1
        h, oy = self._typical(label)
        for _ in range(25):
            g = self.rng.choice(pool).unpack()
            s = g.sprites[0]
            if abs(math.log(s.pixel_height / h)) < 0.45 and abs(s.bitmap_origin.y - oy) < 0.2:
                break
        k = scale * PX_SP / SRC_SP
        if max_w:
            k = min(k, max_w / s.pixel_width)
        if max_h:
            k = min(k, max_h / s.pixel_height)
        x -= side * (s.pixel_width / 2 * k - 1.5)
        rot = math.radians(self.rng.gauss(0, 2))
        R = k * np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
        for s in g.sprites:
            off = s.transform.matrix[:, 2] * MM
            o = np.array([s.bitmap_origin.x * s.pixel_width + 2, s.bitmap_origin.y * s.pixel_height + 2]) - off
            self._blend(self._alpha(s), np.hstack([R, (np.array([x, y]) - R @ o)[:, None]]))

    def bild(self, a, x, y, scale, fx, fy, winkel=0.0):
        """Fertiges Bild (Deckung, 28,75 px je Zwischenraum); (fx, fy) ist der Punkt darin, der auf (x, y) kommt."""
        a = cv2.GaussianBlur(np.pad(a, 2), (0, 0), .7)
        k, r = scale * PX_SP / SRC_SP, math.radians(-winkel)
        R = k * np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        o = np.array([fx * (a.shape[1] - 4) + 2, fy * (a.shape[0] - 4) + 2])
        self._blend(a, np.hstack([R, (np.array([x, y]) - R @ o)[:, None]]))

    def line(self, label, p, q, scale=1.0, max_dick=None):
        """Echter Strich, auf die Strecke p-q gelegt; die Strichdicke bleibt erhalten, höchstens max_dick Zwischenräume."""
        p, q = np.array(p, float), np.array(q, float)
        length = np.linalg.norm(q - p)
        if length < 1:
            return
        if not length < MAX_STRICH:
            raise ValueError("Strich zu lang")
        pool = self.li.glyphs_by_label_and_style.get((label, self.writer)) or self.li.glyphs_by_label[label]
        for _ in range(12):
            g = pool.pick_line(length / PX_SP * SRC_SP / MM, self.rng).unpack()
            s = g.sprites[0]
            o = np.array([s.bitmap_origin.x * s.pixel_width + 2, s.bitmap_origin.y * s.pixel_height + 2])
            a = np.array([g.start_point.point.x, g.start_point.point.y]) * MM + o
            b = np.array([g.end_point.point.x, g.end_point.point.y]) * MM + o
            own = np.linalg.norm(b - a)
            if own > max(s.pixel_width, s.pixel_height) * .85 - 4 and length / PX_SP * SRC_SP / max(own, 1) < 1.7:
                break
        else:
            return self.stroke([p, q], 4.5 if "beam" in label else 2.8)

        if max_dick:
            scale *= min(1, max_dick * SRC_SP / max((s.bitmap[..., 3] > 127).sum() / max(own, 1), 1))

        def frame(u, v, t):
            d = (v - u) / np.linalg.norm(v - u)
            return np.float32([u, v, u + np.array([-d[1], d[0]]) * t])
        self._blend(self._alpha(s), cv2.getAffineTransform(
            frame(a, b, 10), frame(p, q, 10 * scale * PX_SP / SRC_SP)).astype(float))

    def stroke(self, pts, width, taper=False):
        """Freier Federstrich mit leichtem Zittern, für Bögen, Gabeln, Akzente."""
        pts = np.array(pts, float)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if not seg[-1] < MAX_STRICH:      # auch NaN
            raise ValueError("Strich zu lang")
        n = max(int(seg[-1] * 2), 2)
        t = np.linspace(0, seg[-1], n)
        xy = np.c_[np.interp(t, seg, pts[:, 0]), np.interp(t, seg, pts[:, 1])]
        ph = [self.rng.uniform(0, 6.3) for _ in range(3)]
        wob = 0.5 * np.sin(t / 17 + ph[0]) + 0.35 * np.sin(t / 7 + ph[1])
        w = width * self.feder * (1 + 0.18 * np.sin(t / 29 + ph[2]))
        if taper:
            w = w * (0.45 + 0.55 * np.sin(np.linspace(0.15, math.pi - 0.15, n)))
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 10, 0)
        x1, y1 = np.ceil(xy.max(0)).astype(int) + 10
        roi = self.ink[y0:y1, x0:x1]
        if not roi.size:
            return
        mask = np.zeros(roi.shape, np.uint8)
        for (x, y), d, r in zip(xy - (x0, y0), wob, w / 2):
            cv2.circle(mask, (round((x + d * .4) * 16), round((y + d) * 16)), max(round(r * 16), 8), 255, -1, cv2.LINE_AA, 4)
        np.maximum(roi, mask.astype(np.float32) / 255, out=roi)


NUM = r"-?\d+(?:\.\d+)?"


def nums(s):
    return [float(v) for v in re.findall(NUM, s)]


def walk(svg, system=None):
    """Liefert (Klassenpfad, Gruppen-ID, Element) mit absoluten Koordinaten-Offsets.
    system: nur das so vielte System (ab 0)."""
    out, seen = [], [-1]

    def rec(el, classes, gid, ox, oy):
        tag = el.tag.split("}")[-1]
        if tag in ("defs", "desc", "style"):
            return
        if tag == "g":
            cls = (el.get("class") or "").split()
            if "placeholder" in cls or "bounding-box" in cls:
                return
            m = re.match(rf"translate\(({NUM}),\s*({NUM})\)", el.get("transform") or "")
            if m:
                ox, oy = ox + float(m[1]), oy + float(m[2])
            if cls and cls[0] == "system":
                seen[0] += 1
                if system is not None and seen[0] != system:
                    return
            if cls:
                classes = classes + [cls[0]]
                if cls[0] in ("note", "chord", "rest", "beam", "beamSpan", "arpeg", "fTrem") and "chord" not in classes[:-1]:
                    gid = el.get("id")
        elif tag in ("use", "path", "polygon", "ellipse", "rect", "text", "polyline"):
            out.append((tag, classes, gid, el, ox, oy))
            return
        for c in el:
            rec(c, classes, gid, ox, oy)
    rec(ET.fromstring(svg), [], None, 0.0, 0.0)
    return out


def bezier(p, n=40):
    t = np.linspace(0, 1, n)[:, None]
    a, b, c, d = np.array(p, float).reshape(4, 2)
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


def render_page(svg, repo, writer, make_paper, rng, bboxes, system=None, m=1.0, stil=None):
    """make_paper(Breite, Höhe in px) -> BGR. stil: feste Farben und Strichbreiten einer Quelle (tinte, linie, linie_breite, taktstrich). Mit system wird nur dieses System gezeichnet und zugeschnitten."""
    stil = stil or {}
    W, H = (int(round(v * 10 * K)) for v in nums(re.search(r'viewBox="([^"]+)"', svg)[1])[2:])
    items, hand = walk(svg, system), Hand(writer, rng, m)
    if hasattr(repo, "fuer"):                   # beide Zeichensätze, siehe zeichensatz_omniomr.py
        repo, writer = repo.fuer(writer)
    if system is not None:
        ys = [nums(el.get("d"))[1] + oy for tag, cls, _, el, _, oy in items if tag == "path" and cls and cls[-1] == "staff"]
        top = min(ys) - 14 * SP
        items = [(t, c, g, e, ox, oy - top) for t, c, g, e, ox, oy in items]
        H, W = int((max(ys) - min(ys) + 28 * SP) * K), int(W * 1.25)
        if not (0 < H < 12000 and W < 12000 and max(map(abs, ys)) < 1e7):      # Verovio: übergelaufene Koordinaten
            raise ValueError("Satz mit unsinnigen Koordinaten")
    pen, staff = Pen((H, W), repo, writer, rng, rng.uniform(*stil.get("feder", (.85, 1.25))) if m != 1 else 1.0), np.zeros((H, W), np.uint8)
    spalten, ta, zy, kopf_y, halbe = [], [], set(), {}, set()
    for tag, cls, gid, el, ox, oy in items:
        c = cls[-1] if cls else ""
        if tag == "use" and c in ("notehead", "rest"):
            x, y = nums(el.get("transform"))[:2]
            code = (el.get("{http://www.w3.org/1999/xlink}href") or el.get("href"))[1:5]
            spalten.append(x + ox + 110)
            if c == "notehead" or code in ("E0A2", "E0A3", "E0A4"):
                kopf_y.setdefault(gid, []).append(y + oy)
                if code == "E0A3":
                    halbe.add(gid)
        elif tag == "path" and c == "barLine":
            ta.append(nums(el.get("d"))[0] + ox)
        elif tag == "path" and c == "staff":
            zy.add(round(nums(el.get("d"))[1] + oy))
    gruppen = []
    for y in sorted(zy):
        if gruppen and y - gruppen[-1][-1] < 1.5 * SP:
            gruppen[-1].append(y)
        else:
            gruppen.append([y])
    warp = Warp(rng, m, spalten, ta, [sum(g) / len(g) for g in gruppen])
    # Taktstriche: was ohne Lücke untereinander steht, ist ein einziger Federzug durch alle Zeilen
    stuecke = {}
    for tag, cls, gid, el, ox, oy in items:
        if tag == "path" and cls and cls[-1] == "barLine":
            v = nums(el.get("d"))
            stuecke.setdefault(round(v[0] + ox), []).append((v[1] + oy, v[3] + oy, float(el.get("stroke-width", 30))))
    zuege = []          # [x, oben, unten, Strichbreite]
    for x, st in sorted(stuecke.items()):
        for ya, yb, wd in sorted(st):
            if zuege and zuege[-1][0] == x and ya - zuege[-1][2] < 10:
                zuege[-1][2] = max(yb, zuege[-1][2])
            else:
                zuege.append([x, ya, yb, wd])
    linie_dy = {y: clip(rng.gauss(0, .025 * m), .06) * SP for g in gruppen for y in g}      # Rastral
    braces = []
    skipped, heads, drawn = Counter(), [], Counter()
    jit = {}

    def jit_(sigma, grenze):
        return clip(rng.gauss(0, sigma * m), grenze * min(m, 1.25))

    def dx(gid):
        """Jede Note bzw. jeder Akkord rückt als Ganzes ein wenig."""
        if gid not in jit:
            jit[gid] = jit_(0.10, 0.22) * SP
        return jit[gid]

    # 1) Balken und Hälse vorab einsammeln, damit Halsende und Balken gemeinsam wandern
    beams, stems = {}, []
    for n, (tag, cls, gid, el, ox, oy) in enumerate(items):
        if tag == "polygon" and cls and any(c in ("beam", "beamSpan", "fTrem") for c in cls):
            p = np.array(nums(el.get("points"))).reshape(-1, 2) + (ox, oy)
            x0, x1 = p[:, 0].min(), p[:, 0].max()
            y0, y1 = p[p[:, 0] == x0, 1].mean(), p[p[:, 0] == x1, 1].mean()
            key = gid if cls[-1] in ("beam", "beamSpan", "fTrem") else cls[-1] + str(n)
            b = beams.setdefault(key, dict(polys=[], dl=jit_(.16, .3) * SP, dr=jit_(.16, .3) * SP))
            b["polys"].append((x0, y0, x1, y1))
        elif tag == "path" and cls and cls[-1] == "stem":
            x, ya, x2, yb = nums(el.get("d"))[:4]
            if abs(x - x2) < 1:
                stems.append((x + ox, ya + oy, yb + oy, gid))
    for b in beams.values():
        b["x0"], b["x1"] = min(p[0] for p in b["polys"]), max(p[2] for p in b["polys"])

    def beam_dy(b, x):
        t = (x - b["x0"]) / max(b["x1"] - b["x0"], 1)
        return b["dl"] + (b["dr"] - b["dl"]) * t

    def beam_at(x, y):
        for b in beams.values():
            for x0, y0, x1, y1 in b["polys"]:
                if x0 - 40 <= x <= x1 + 40 and abs(y0 + (y1 - y0) * (x - x0) / max(x1 - x0, 1) - y) < 0.5 * SP:
                    return b
        return None

    arp = {}
    for tag, cls, gid, el, ox, oy in items:
        if tag == "use" and cls[-1] == "arpeg":
            x, y = nums(el.get("transform"))[:2]
            arp.setdefault(gid, []).append((x + ox, y + oy))
    for (x, y), *rest in arp.values():      # Verovio dreht die waagrechte Welle um den ersten Punkt nach oben
        ende = y - (rest[-1][0] - x if rest else 0) - 142
        yy = np.arange(ende, y, 8)
        pen.stroke([warp(x - 40 + 34 * math.sin(v / 142 * 2 * math.pi), v) for v in yy], 2.8)
        drawn["arpeggio"] += 1

    # Verovio setzt Hälse von 3,5 Zwischenräumen; echte Hände schreiben kürzer, schräg und jeder anders
    kurz = min(max(hand.mitte("hals_laenge") / 3.5 * rng.uniform(.95, 1.12), .6), 1.1)
    hals = {}
    for x, ya, yb, gid in stems:
        r = 1 if yb > ya else -1                                     # +1: Halsspitze unten
        ky = kopf_y.get(gid) or [ya]
        aussen = max(ky) if r > 0 else min(ky)                       # Kopf, der der Spitze am nächsten liegt
        hals[(x, yb)] = dict(r=r, l=abs(yb - aussen), b=beam_at(x, yb))

    def neigen(b, hs, lagen):
        """Balken steigen nach Gewohnheit nach rechts an, auch bei gleicher Tonhöhe. stil["balken"]: Grad bei Hälsen (ab, auf), Streuung."""
        x0, y0, x1, y1 = b["polys"][0]
        r, breit = hs[0][1]["r"], max(b["x1"] - b["x0"], SP)
        druck = math.degrees(math.atan((y0 - y1) / max(x1 - x0, 1)))          # + steigt nach rechts
        ab, auf, streu = stil["balken"]
        mehr = rng.gauss(ab if r > 0 else auf, streu) * min(1, 9 * SP / breit)
        if druck < -4 and rng.random() < .7:                                  # klar fallende Figuren bleiben meist fallend
            mehr *= .15
        if druck > 4:
            mehr *= .5
        hub = (math.tan(math.radians(min(druck + mehr, 26))) - math.tan(math.radians(druck))) * breit
        if hub <= 0:
            return
        hub = min(hub, 3 * SP)
        b["dl"] += hub / 2
        b["dr"] -= hub / 2
        # kein Hals darf zu kurz werden: sonst rückt der ganze Balken nach außen
        fehlt = max((2.0 + .7 * lagen) * SP - (h["l"] + r * beam_dy(b, x)) for x, h in hs)
        if fehlt > 0:
            b["dl"] += r * fehlt
            b["dr"] += r * fehlt

    for b in beams.values():
        hs = [h for h in hals.values() if h["b"] is b]
        if hs and len({h["r"] for h in hs}) == 1:
            lagen = len({round(p[1] - beam_at_y) for p in b["polys"] for beam_at_y in [b["polys"][0][1]]})
            rueck = min((1 - kurz) * 3.5 * SP, min(h["l"] for h in hs) - (2.0 + .7 * lagen) * SP)
            if rueck > 0:
                b["dl"] -= hs[0]["r"] * rueck
                b["dr"] -= hs[0]["r"] * rueck
        if hs and len({h["r"] for h in hs}) == 1 and "balken" in stil:
            neigen(b, [(x, h) for (x, _), h in hals.items() if h["b"] is b], lagen)
    # Wo sitzt der Hals am Kopf? Versatz der Kopfmitte gegen den Hals, je Note bzw. Akkord
    def ort_art(gid, auf):                                       # Bruckner setzt den Hals halber Noten anders an als den der schwarzen
        k = "hals_ort_auf" if auf else "hals_ort_ab"
        return k + "_halb" if gid in halbe and len(hand.eigen.get(k + "_halb", [])) >= 8 else k
    ort = {gid: -hand(ort_art(gid, yb < ya), *((-.1, .8) if yb < ya else (-.8, .8))) * SP for x, ya, yb, gid in stems}
    # Bruckners halbe Noten haben den Hals auch abwärts rechts: dann wandert der Hals, der Kopf bleibt an seinem Platz
    hdx = {}
    if "balken" in stil:
        for x, ya, yb, gid in stems:
            if gid in halbe and yb > ya and ort[gid] < -.2 * SP:
                hdx[gid] = .55 * SP - ort[gid]
    koepfe = []         # (x im Druck, y, Verschiebung)
    for tag, cls, gid, el, ox, oy in items:
        if tag == "use" and cls[-1] == "notehead":
            x, y, sc = nums(el.get("transform"))[:3]
            x, sc = x + ox, sc / .72
            mitte = x + 110 * sc
            own = [t for t in stems if t[3] == gid]
            v = dx(gid)
            if own:
                sx, ya, yb, _ = min(own, key=lambda t: abs(t[0] - mitte))
                if (sx > mitte) == (yb < ya):                         # Kopf auf der üblichen Seite
                    v += sx + (ort[gid] + hdx.get(gid, 0)) * sc - mitte
            koepfe.append((mitte, y + oy, v))

    def kopf_versatz(x, y):
        near = [(abs(k[0] - x) + .5 * abs(k[1] - y), k[2]) for k in koepfe if abs(k[0] - x) < SP and abs(k[1] - y) < 5 * SP]
        return min(near)[1] if near else 0.0

    tips = {}
    for (x, yb), h in hals.items():
        if h["b"]:
            ty = beam_dy(h["b"], x)
            l = h["l"] + h["r"] * ty
        elif h["l"] < 2.7 * SP:                                      # Vorschlagsnoten
            l = h["l"] * (1 + jit_(.06, .12))
            ty = h["r"] * (l - h["l"])
        else:
            l = min(max(h["l"] * kurz + jit_(.4, .9) * SP, 2.0 * SP), 1.3 * h["l"])
            ty = h["r"] * (l - h["l"])
        tips[(x, yb)] = (-h["r"] * math.tan(math.radians(hand("hals_neigung", -14, 14))) * l, ty)

    def stem_dx(x, y, spitze=False):
        """Verschiebung des Halses an der Stelle x; y entscheidet zwischen Hälsen, die in mehreren Zeilen untereinander stehen."""
        near = [(abs(s[2] - y) + abs(s[0] - x), s[3], (s[0], s[2])) for s in stems if abs(s[0] - x) < 30]
        if not near:
            return 0.0
        _, g, key = min(near, key=lambda t: t[0])
        return dx(g) + hdx.get(g, 0) + (tips[key][0] if spitze else 0.0)

    def mit_balken(x, y):
        """Triolenklammern und -ziffern weichen aus, wenn ihr Balken nach außen gerückt ist."""
        if "balken" not in stil:
            return y
        for b in beams.values():
            for x0, y0, x1, y1 in b["polys"]:
                t = y0 + (y1 - y0) * (min(max(x, x0), x1) - x0) / max(x1 - x0, 1)
                if x0 - SP < x < x1 + SP and abs(y - t) < 2.6 * SP:
                    weg = beam_dy(b, min(max(x, b["x0"]), b["x1"]))
                    return y + weg if weg * (y - t) > 0 else y
        return y

    def glatt(pts):
        """Bögen und Gabeln: nur die Enden folgen der Verformung, dazwischen bleibt die Linie glatt."""
        pts = np.array(pts, float)
        a, b = (np.array(warp(*pts[k])) - pts[k] * K for k in (0, -1))
        t = np.linspace(0, 1, len(pts))[:, None]
        return pts * K + a * (1 - t) + b * t

    takt_tinte = np.zeros((H, W), np.float32) if "takt_farbe" in stil else None

    def taktstrich(pts, breite):
        """Mit stil["takt_farbe"]: eigene Tinte, leicht wellig geführt."""
        if takt_tinte is None:
            return pen.stroke(pts, breite)
        pts = np.array(pts, float)
        y, lang = pts[:, 1], np.ptp(pts[:, 1]) / PX_SP
        amp = stil["takt_welle"] * (.7 + min(lang, 40) / 25) * PX_SP
        for wl in (rng.uniform(5, 9), rng.uniform(10, 18), rng.uniform(20, 40)):
            pts[:, 0] += amp * rng.uniform(.4, 1) * np.sin(2 * math.pi * y / (wl * PX_SP) + rng.uniform(0, 6.3))
        normal, pen.ink = pen.ink, takt_tinte
        pen.stroke(pts, breite * rng.uniform(.8, 1.25))
        pen.ink = normal

    def eigen(name, x, y, hoch):
        """Zeichen aus der Handschrift selbst (stil["zeichen"]), mittig, höchstens hoch Zwischenräume."""
        a = cv2.imdecode(rng.choice(stil["zeichen"][name]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        pen.bild(a, x, y, min(1, hoch * SRC_SP / a.shape[0], 1.9 * SRC_SP / a.shape[1]), .5, .5, rng.gauss(0, 2))

    if hasattr(stil.get("text"), "hindernis"):                   # worauf Worte nicht liegen dürfen: Köpfe, Vorzeichen, Punkte (9), Hälse, Balken (4), Zeilen (1)
        hind = np.zeros((H, W), np.uint8)
        pkt = lambda x, y: tuple(int(v) for v in warp(x, y))  # noqa: E731
        for y0, *_, y4 in (g for g in gruppen if len(g) == 5):
            xa, xb = (min(v for v, *_ in zuege), max(v for v, *_ in zuege)) if zuege else (0, W / K)
            cv2.fillPoly(hind, [np.array([pkt(x, y0) for x in np.linspace(xa, xb, 40)] + [pkt(x, y4) for x in np.linspace(xb, xa, 40)])], 1)
        for x, ya, yb, gid in stems:
            cv2.line(hind, pkt(x + dx(gid), ya), pkt(x + dx(gid), yb + tips[(x, yb)][1]), 4, 7)
        for b in beams.values():
            for x0, y0, x1, y1 in b["polys"]:
                cv2.line(hind, pkt(x0, y0 + beam_dy(b, x0)), pkt(x1, y1 + beam_dy(b, x1)), 4, 12)
        for x, ya, yb, _ in zuege:
            cv2.line(hind, pkt(x, ya), pkt(x, yb), 4, 6)
        for tag, cls, gid, el, ox, oy in items:
            if cls and cls[-1] == "hairpin" and tag in ("path", "polyline"):
                g = np.array(nums(el.get("points") or el.get("d"))).reshape(-1, 2) + (ox, oy)
                cv2.polylines(hind, [np.array([pkt(*p) for p in g])], False, 4, 6)
        for x, y, v in koepfe:
            cv2.circle(hind, pkt(x + v, y), int(.95 * PX_SP), 9, -1)
        for tag, cls, gid, el, ox, oy in items:
            if tag == "use" and cls[-1] in ("accid", "keyAccid", "rest", "mRest", "clef", "meterSig", "artic", "fermata"):
                x, y = nums(el.get("transform"))[:2]
                cv2.ellipse(hind, pkt(x + ox + .5 * SP, y + oy), (int(.7 * PX_SP), int(1.1 * PX_SP)), 0, 0, 360, 9, -1)
            elif tag == "text" and cls[-1] == "syl" and el.get("x"):
                x, y, n = float(el.get("x")) + ox, float(el.get("y")) + oy, len("".join(el.itertext()).strip())
                cv2.rectangle(hind, pkt(x, y - 1.5 * SP), pkt(x + (n + .5) * SP, y + .6 * SP), 9, -1)
            elif tag == "ellipse" and cls[-1] == "dots":
                cv2.circle(hind, pkt(float(el.get("cx")) + ox, float(el.get("cy")) + oy), int(.45 * PX_SP), 9, -1)
        stil["text"].hindernis = hind

    # 2) Zeichnen
    for tag, cls, gid, el, ox, oy in items:
        c = cls[-1] if cls else ""
        if "text" in stil and stil["text"](pen, warp, tag, c, el, ox, oy):      # Worte und Dynamik, siehe bruckner_5_stueck.py
            continue
        if tag == "use":
            href = el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
            code = href[1:5]
            x, y, sc = nums(el.get("transform"))[:3]
            x, y, sc = x + ox, y + oy, sc / 0.72
            if c == "artic" or code in ("E4C0", "E4C1"):
                drawn[ARTIK.get(code, "artik_ohne_ziel")] += 1
            if c == "arpeg" or code in OHNE_ZIEL:
                continue
            if code in ("E220", "E221", "E222"):      # Tremolostriche am Hals
                n = int(code[-1]) + 1
                near = min(tips, key=lambda t: abs(t[0] - x) + abs(t[1] - y) * .2, default=None)
                tx, ty = tips[near] if near and abs(near[0] - x) < 30 else (0, 0)
                px, py = warp(x + stem_dx(x, y) + tx * .5, y + ty * .5)
                for k in range(n):
                    yk = py + (k - (n - 1) / 2) * 13 + rng.gauss(0, 1)
                    pen.stroke([(px - 14, yk + 6), (px + 14, yk - 6)], 4)
                drawn["tremolo"] += 1
            elif code == "E566":              # Triller
                px, py = warp(x, y)
                pen.stroke([(px + 7, py - 33), (px + 4, py - 8), (px + 8, py - 1), (px + 14, py - 4)], 2.8)
                pen.stroke([(px, py - 20), (px + 17, py - 22)], 2.4)
                pen.stroke([(px + 19, py - 19), (px + 18, py - 1)], 2.8)
                pen.stroke([(px + 18, py - 13), (px + 24, py - 20), (px + 30, py - 18)], 2.4)
                drawn["triller"] += 1
            elif code in ("E59D", "E59E"):    # Trillerschlange
                xs = np.arange(x, x + 176, 12)
                pen.stroke([warp(v, y + 22 * math.sin((v - x) / 88 * 2 * math.pi)) for v in xs], 2.4)
            elif code in ("E567", "E568"):    # Doppelschlag
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                a = np.linspace(0, 2 * math.pi, 30)
                f = 1 if code == "E567" else -1
                pen.stroke(np.c_[px + 20 * np.cos(a / 2 + math.pi), py - 9 - f * 9 * np.sin(a)], 3)
            elif code in ("E56C", "E56D"):    # Pralltriller, Mordent
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                pen.stroke([(px - 20, py - 4), (px - 11, py - 14), (px - 2, py - 4), (px + 8, py - 14), (px + 19, py - 5)], 3)
                if code == "E56D":
                    pen.stroke([(px, py - 20), (px, py + 4)], 2.6)
            elif code in ("E26A", "E26B", "E26C", "E26D"):   # Klammern um Vorzeichen
                px, py = warp(x + bboxes.get(code, 0) * .72 * sc + dx(gid), y)
                f = -1 if code in ("E26A", "E26C") else 1
                eck = 2 if code in ("E26C", "E26D") else 0
                pen.stroke([(px - f * 4, py - 24), (px + f * (2 + eck), py - 24 * (eck / 2) - 10 * (1 - eck / 2)),
                            (px + f * (2 + eck), py + 24 * (eck / 2) + 10 * (1 - eck / 2)), (px - f * 4, py + 24)], 2.4)
            elif code == "E264":              # Doppel-Be
                px, py = warp(x + bboxes.get(code, 0) * .72 * sc + dx(gid), y)
                pen.glyph("smufl::accidentalFlat", px - 9, py, sc * .9)
                pen.glyph("smufl::accidentalFlat", px + 8, py, sc * .9)
                drawn["vorzeichen"] += c == "accid"
            elif code in ("E244", "E245"):    # 32stel-Fähnchen: 16tel und eines mehr
                x += 9
                key = min(tips, key=lambda t: abs(t[0] - x) + abs(t[1] - y))
                px, py = warp(x + dx(gid) + tips[key][0], y + tips[key][1])
                up = code == "E244"
                pen.glyph("smufl::flag16thUp" if up else "smufl::flag16thDown", px, py, sc)
                pen.glyph("smufl::flag8thUp" if up else "smufl::flag8thDown", px, py + (30 if up else -30), sc)
            elif code in ("E4A0", "E4A1"):      # Akzent: zwei Striche
                cx = x + bboxes.get(code, 0) * .72
                s = -1 if code == "E4A0" else 1
                px, py = warp(cx, y + s * .45 * SP)
                if "zeichen" in stil:
                    eigen("akzent", px, py + s * .3 * PX_SP, 1.05)
                else:
                    pen.stroke([(px - 17, py - 9), (px + 16, py), (px - 17, py + 9)], 3)
            elif code in ("E4C0", "E4C1"):    # Fermate: Bogen und Punkt
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                s = -1 if code == "E4C0" else 1
                a = np.linspace(0, math.pi, 25)
                pen.stroke(np.c_[px + 27 * np.cos(a), py + s * 24 * np.sin(a)], 3.2)
                pen.glyph("smufl::augmentationDot", px, py + s * 6, 1.1)
            elif code in ("E4A4", "E4A5"):    # Tenuto
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                pen.stroke([(px - 13, py), (px + 13, py + rng.gauss(0, 1.5))], 3)
            elif code in ("E4A6", "E4A7", "E4A8", "E4A9"):    # Staccatissimo
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                s = -1 if code in ("E4A6", "E4A8") else 1
                pen.stroke([(px, py), (px + rng.gauss(0, 1), py + s * 17)], 4)
            elif code in ("E4AC", "E4AD"):    # starker Akzent
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                s = -1 if code == "E4AC" else 1
                if "zeichen" in stil and s < 0:
                    eigen("keil", px, py - .85 * PX_SP, 1.25)
                else:
                    pen.stroke([(px - 10, py), (px, py + s * 22), (px + 10, py)], 3)
            elif code == "E08B":              # Alla breve
                px, py = warp(x + bboxes.get(code, 0) * .72, y)
                pen.glyph("smufl::timeSigCommon", px, py, sc)
                pen.stroke([(px + 2, py - 34), (px, py + 34)], 3)
            elif code in ("E882", "E883", "E884", "E885", "E886", "E887", "E888"):   # Tuolenziffer
                px, py = warp(x + bboxes.get(code, 0) * .72 * sc, mit_balken(x + 60, y) - .5 * SP * sc)
                if code == "E883" and "zeichen" in stil:
                    eigen("3", px, py, 1.5)
                else:
                    pen.glyph(f"smufl::timeSig{code[-1]}", px, py, .62, max_w=1.5 * PX_SP, max_h=1.6 * PX_SP)
                drawn["tuolenziffern"] += 1
            elif code == "E081":              # Ziffer 1 fehlt in MUSCIMA++: ein Strich
                px, py = warp(x + bboxes[code] * .72, y)
                pen.stroke([(px - 6, py - 12), (px + 2, py - 20), (px, py + 20)], 3)
            elif code == "E044":              # Wiederholungspunkt
                pen.glyph("smufl::augmentationDot", *warp(x + bboxes.get(code, 0) * .72, y), 1.2)
            elif code == "E052":              # Violinschlüssel mit 8 darunter
                px, py = warp(x + bboxes["E050"] * .72, y)
                pen.glyph("smufl::gClef", px, py, sc)
                pen.glyph("smufl::timeSig8", px, py + 62, .5)
            elif code in GLYPHS:
                label, align = GLYPHS[code]
                if code in KLEIN:
                    sc *= .7
                is_head, side = label.startswith("smufl::notehead"), 0
                if align == "o":              # Fähnchen hängt am (verschobenen) Halsende
                    x += 9
                    key = min(tips, key=lambda t: abs(t[0] - x) + abs(t[1] - y))
                    px, py = warp(x + dx(gid) + tips[key][0], y + tips[key][1])
                else:
                    jx = dx(gid) if gid else jit_(.07, .15) * SP
                    if c == "keyAccid":
                        jx += jit_(.05, .1) * SP
                    elif c == "accid":                # gemessener Abstand zum Kopf, im Druck rund 0,25
                        jx -= min(max(hand("vorz_abstand", -.1, .9) - .25, -.15), .4) * SP
                        # rechter Rand statt Mitte (breite Formen liefen sonst in den Kopf); der Kopf kann selbst nach links gerückt sein
                        side = 1
                        jx += HALB.get(code, .4) * sc * SP + min(kopf_versatz(x + 1.6 * SP * sc, y), 0)
                    jy = jit_(.08, .18) * SP
                    # bboxes zählt in Font-Einheiten, 250 pro Zwischenraum
                    px, py = warp(x + bboxes.get(code, 0) * .72 * sc + jx, y + jy)
                    if is_head:
                        own = [t[0] for t in stems if t[3] == gid]
                        if own:
                            sx = min(own, key=lambda v: abs(v - x - 110 * sc))
                            side = 1 if sx > x + 110 * sc else -1
                            hoch = next(t[2] < t[1] for t in stems if t[3] == gid and t[0] == sx)
                            if (side == 1) == hoch:
                                px, side = warp(sx + dx(gid) + (ort[gid] + hdx.get(gid, 0)) * sc, y)[0], 0
                            else:                         # zweite Note einer Sekunde, auf der anderen Seite
                                px = warp(sx + dx(gid), y)[0]
                        heads.append((px - side * 12 * sc, py, jy / SP))
                        drawn["noten"] += 1
                    elif c in ("rest", "mRest"):
                        drawn["pausen"] += 1
                    elif c == "accid":
                        drawn["vorzeichen"] += 1
                ziffer = label[-1].isdigit() and label.startswith("smufl::timeSig")     # zwei übereinander, je zwei Zwischenräume hoch
                pen.glyph(label, px, py, sc, side, max_w=26 if c == "keyAccid" else 2.2 * PX_SP if ziffer else None, max_h=2.3 * PX_SP if ziffer else None)
            else:
                skipped[f"{c}:{code}"] += 1
        elif tag == "path":
            v = nums(el.get("d"))
            if c == "staff":
                y = v[1] + oy
                xs = np.arange(v[0] + ox, v[2] + ox + 1, 60)
                pts = np.array([warp(x, y + linie_dy.get(round(y), 0)) for x in np.r_[xs, v[2] + ox]])
                cv2.polylines(staff, [np.round(pts * 16).astype(np.int32)], False, 255, stil.get("linie_breite", 1), cv2.LINE_AA, 4)
            elif c == "stem" and abs(v[0] - v[2]) >= 1:      # Schrägstrich
                pen.stroke([warp(v[0] + ox + dx(gid), v[1] + oy), warp(v[2] + ox + dx(gid), v[3] + oy)], 2.4)
                drawn["schraegstrich"] += 1
            elif c == "stem":
                x, ya, yb = v[0] + ox, v[1] + oy, v[3] + oy
                tx, ty = tips[(x, yb)]
                hx = x + hdx.get(gid, 0)
                lose = rng.random() < .1                # meist berührt der Hals den Kopf, manchmal bleibt eine Lücke
                ansatz = (1 if yb > ya else -1) * hand("hals_ansatz", -.1, .8 if lose else .36) * SP
                ueber = 0.0                              # der Hals läuft durch den Balken hindurch
                if "ueberstand" in stil and hals[(x, yb)]["b"]:
                    ueber = (1 if yb > ya else -1) * min(max(rng.gauss(*stil["ueberstand"]), 0), 1.0) * SP
                pen.line("smufl::stem", warp(hx + dx(gid) + tx * ansatz / (yb + ty - ya or 1), ya + ansatz),
                         warp(hx + dx(gid) + tx * (1 + ueber / (yb + ty - ya or 1)), yb + ty + ueber))
            elif c == "ledgerLines":
                e0, e1, jy = (rng.gauss(0, .08) * SP for _ in range(3))
                kv = kopf_versatz((v[0] + v[2]) / 2 + ox, v[1] + oy)
                pen.line("smashcima::legerLine", warp(v[0] + ox + e0 + kv, v[1] + oy + jy * .6), warp(v[2] + ox + e1 + kv, v[3] + oy + jy * .6))
            elif c == "barLine":
                pass                          # als ganzer Zug, siehe unten
            elif c in ("slur", "tie", "lv") and len(v) >= 14:
                a, b = bezier(v[:8]), bezier(v[6:14])[::-1]
                mid = (a + b) / 2 + (ox, oy)
                t = np.linspace(0, 1, len(mid))
                bow = np.sin(np.pi * t) * rng.gauss(0, .15) * SP
                mid = mid + np.c_[np.interp(t, [0, 1], [rng.gauss(0, .15) * SP, rng.gauss(0, .15) * SP]), bow]
                pen.stroke(glatt(mid), 3.4, taper=True)
                drawn[c] += 1
            elif c == "grpSym" and "C" in (el.get("d") or ""):
                braces.append((min(v[1::2]) + oy, max(v[1::2]) + oy, max(v[0::2]) + ox))
            elif c in ("hairpin", "system", "grpSym", "measure", "tupletBracket"):
                pts = np.array(v).reshape(-1, 2) + (ox, oy)
                if c == "tupletBracket":
                    pts = np.array([(a, mit_balken(a, b)) for a, b in pts])
                if c == "system" and "takt_farbe" in stil:
                    taktstrich([warp(*p) for p in np.linspace(pts[0], pts[-1], 40)], stil["taktstrich"])
                else:
                    pen.stroke([warp(*p) for p in pts], 3)
            else:
                skipped[f"{c}:path"] += 1
        elif tag == "polyline":
            pts = np.array(nums(el.get("points"))).reshape(-1, 2) + (ox, oy)
            if c == "tupletBracket":
                pts = np.array([(a, mit_balken(a, b)) for a, b in pts])
            pen.stroke([warp(*p) for p in pts], 3)
        elif tag == "ellipse":
            drawn["punkte"] += c == "dots"
            jx, jy = (jit_(.13, .25), hand("punkt_dy", -.3, .3)) if c == "dots" else (0, jit_(.07, .15))
            pen.glyph("smufl::augmentationDot", *warp(float(el.get("cx")) + ox + dx(gid) + jx * SP, float(el.get("cy")) + oy + jy * SP))
        elif tag == "rect" and c == "barLine":
            x, y, w, h = (float(el.get(k)) for k in ("x", "y", "width", "height"))
            pen.stroke([warp(x + w / 2 + ox, y + oy), warp(x + w / 2 + ox, y + h + oy)], max(3, w * K))
        elif tag != "polygon":
            skipped[f"{c}:{tag}"] += 1

    vorher = None
    for x, ya, yb, wd in zuege:
        if vorher and abs(x - vorher[0]) < 1.2 * SP and abs(ya - vorher[1]) < SP and abs(yb - vorher[2]) < SP:
            schief, bauch, oben, unten = vorher[3]                    # zweiter Strich eines Doppelstrichs: parallel
        else:
            h = yb - ya
            # lange Züge werden fast senkrecht geführt, sonst liefen sie in die Noten
            schief = clip(math.tan(math.radians(hand("taktstrich_neigung", -10, 10))) * h / 2, min(.45, .3 + .004 * h / SP) * SP)
            bauch = jit_(.05, .12) * SP * min(h / (12 * SP), 1.5)
            oben, unten = jit_(.18, .4) * SP, jit_(.18, .4) * SP
        vorher = (x, ya, yb, (schief, bauch, oben, unten))
        p, q = np.array(warp(x + schief, ya - oben)), np.array(warp(x - schief, yb + unten))
        t = np.linspace(0, 1, 12 if takt_tinte is None else 80)[:, None]
        taktstrich(p * (1 - t) + q * t + np.c_[np.sin(np.pi * t[:, 0]) * bauch * K, np.zeros(len(t))], stil.get("taktstrich", 3.2) if wd < 60 else 8)
    for b in beams.values():
        for x0, y0, x1, y1 in b["polys"]:
            p = warp(x0 + stem_dx(x0, y0, True), y0 + beam_dy(b, x0))
            q = warp(x1 + stem_dx(x1, y1, True), y1 + beam_dy(b, x1))
            # mehrere Balken liegen bei Verovio .75 Zwischenräume auseinander, dickere liefen zusammen
            pen.line("smashcima::beamHook" if x1 - x0 < 1.6 * SP else "smashcima::beam", p, q, max_dick=.42 if len(b["polys"]) > 1 else None)
    for (lo1, hi1, x), (lo2, hi2, _) in zip(braces[::2], braces[1::2]):
        pen.line("smufl::brace", warp(x - 60, min(lo1, lo2)), warp(x - 60, max(hi1, hi2)))

    # 3) Tinte auf Papier
    nrng = np.random.default_rng(rng.randrange(2 ** 31))

    def noise(cell, lo, hi):
        n = nrng.uniform(0, 1, (H // cell + 2, W // cell + 2)).astype(np.float32)
        return lo + (hi - lo) * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC)
    feder = np.ones((len(gruppen) + 2, W // 12 + 2), np.float32)
    tief, weit = rng.uniform(.0, .45) * min(m, 1.3), rng.uniform(14, 45)
    for z in range(len(feder)):
        t = rng.uniform(0, 2)
        for k in range(feder.shape[1]):
            feder[z, k] = 1 - tief * (1 - math.exp(-t))
            t = 0 if t > 1.5 and rng.random() < .03 else t + .5 / weit
    feder = cv2.GaussianBlur(cv2.resize(feder, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 6)
    img = cv2.resize(make_paper(W, H), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    img *= noise(max(W, H) // 3, .93, 1.03)[..., None]     # ungleichmäßige Beleuchtung, ohne Kanten
    schichten = [(cv2.GaussianBlur(staff, (0, 0), .6).astype(np.float32) / 255 * noise(90, .55, 1.15), np.array(stil.get("linie", [70, 85, 100]))),
                   (cv2.GaussianBlur(pen.ink ** stil.get("kraft", 1), (0, 0), .7) * noise(40, .78, 1.02) * feder, np.array(stil.get("tinte") or rng.choice([(28, 32, 42), (30, 45, 66), (22, 24, 28)])))]
    if takt_tinte is not None:
        schichten.insert(1, (cv2.GaussianBlur(takt_tinte, (0, 0), .7) * noise(40, .7, 1.02), np.array(stil["takt_farbe"])))
        pen.ink = np.maximum(pen.ink, takt_tinte)            # für den Zuschnitt
    if "schichten" in stil:                                  # für ganze Seiten: Tinte ohne Papier weitergeben
        stil["schichten"](schichten)
    for a, col in schichten:
        a = np.clip(a, 0, 1)[..., None]
        img = img * (1 - a) + col * a
    img = np.clip(img + nrng.normal(0, 2.2, (H, W, 1)), 0, 255).astype(np.uint8)
    if system is not None:
        yy, xx = np.where((pen.ink > .3) | (staff > 80))
        m = [int(rng.uniform(1.2, 2.6) * PX_SP) for _ in range(4)]
        y0, x0 = max(yy.min() - m[0], 0), max(xx.min() - m[1], 0)
        img = img[y0:yy.max() + m[2], x0:xx.max() + m[3]]
        heads = [(x - x0, y - y0, j) for x, y, j in heads]
    return img, heads, skipped, pen.foreign, drawn


def paper_maker(assets, dom, rng):
    def make(w, h):
        space, mm = AffineSpace(), 1.8 / PX_SP
        MzkQuiltingPaperSynthesizer(assets, dom, rng).synthesize_paper(space, Rectangle(0, 0, w * mm, h * mm))
        return Sprite.many_of_space(space)[0].bitmap[..., :3]
    return make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--writer")
    ap.add_argument("--pages", type=int, default=99)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    gt, removed = filter_musicxml(a.src)
    print("aus der GT entfernt:", dict(removed))
    name = f"{a.src.stem}_s{a.seed}"
    (a.out / f"{name}_gt.musicxml").write_text(gt, encoding="utf-8")
    tk = verovio.toolkit()
    tk.setOptions({"xmlIdSeed": a.seed + 1, "breaks": "encoded" if 'new-system="yes"' in gt else "auto", "svgViewBox": True, "header": "none",
                   "footer": "none", "pageMarginLeft": 110, "pageMarginRight": 70, "pageMarginTop": 90, "pageMarginBottom": 90})
    assert tk.loadData(gt), "Verovio konnte die Datei nicht laden"

    assets = AssetRepository.default()
    repo = assets.resolve_bundle(MuscimaPPGlyphs).load_symbol_repository()
    if (a.writer or "").startswith("omni:"):            # historische Hand: braucht den Zeichensatz aus zeichensatz_omniomr.py
        from zeichensatz_omniomr import Zeichensatz
        repo = Zeichensatz(repo)
        buch = [b for b in repo.buecher if b.startswith(a.writer[5:])]
        assert len(buch) == 1, f"Buch nicht eindeutig. Vorhanden: {repo.buecher}"
        a.writer = "omni:" + buch[0]
    writer = a.writer or rng.choice(sorted(repo.get_all_styles()))
    dom = MzkPaperStyleDomain(assets, rng)
    dom.pick_style() if hasattr(dom, "pick_style") else None
    bboxes = load_bboxes()
    print("Schreiber", writer, "Seiten", tk.getPageCount())
    for i in range(1, min(tk.getPageCount(), a.pages) + 1):
        svg = tk.renderToSVG(i)
        (a.out / f"{name}_print_{i}.svg").write_text(svg, encoding="utf-8")
        img, heads, skipped, foreign, _ = render_page(svg, repo, writer, paper_maker(assets, dom, rng), rng, bboxes)
        cv2.imwrite(str(a.out / f"{name}_hand_{i}.png"), img)
        chk = img.copy()
        for x, y, _ in heads:
            cv2.circle(chk, (round(x), round(y)), 15, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.out / f"{name}_check_{i}.jpg"), chk)
        print(f"Seite {i}: {img.shape} Köpfe {len(heads)} im Druck {svg.count('#E0A4') + svg.count('#E0A3') + svg.count('#E0A2')}",
              "max. vertikale Abweichung %.2f Zwischenräume" % max([abs(h[2]) for h in heads] or [0]),
              "| nicht gezeichnet:", dict(skipped), "| fremder Schreiber:", dict(foreign))


if __name__ == "__main__":
    main()
