"""Dynamik, Tempo- und Vortragsworte in der Hand des Bildes zeichnen. Vorlagen aus out/worte.pkl (worte_bauen.py).

Reihenfolge je Wort: ganzes Wort derselben Hand, aus ihren Buchstaben zusammengesetzt, ganzes Wort einer verwandten Hand, Computer-Schreibschrift.
"""
import pickle
import re
from pathlib import Path

import cv2
import numpy as np

SRC, PX = 28.75, 24.0          # px je Zwischenraum in den Vorlagen und im Bild (wie PX_SP)
SMUFL = {"E520": "p", "E521": "m", "E522": "f", "E523": "r", "E524": "s", "E525": "z", "E526": "n", "E527": "pppppp", "E528": "ppppp", "E529": "pppp", "E52A": "ppp",
         "E52B": "pp", "E52C": "mp", "E52D": "mf", "E52E": "pf", "E52F": "ff", "E530": "fff", "E531": "ffff", "E534": "fp", "E535": "fz", "E536": "sf",
         "E537": "sfp", "E538": "sfpp", "E539": "sfz", "E53A": "sfzp", "E53B": "sffz", "E53C": "rf", "E53D": "rfz"}
DYN = re.compile(r"[pfmszr]{1,6}")
UNTEN = {**dict.fromkeys("pgqyj", .6), "f": .74, "z": .85, "Q": .85}
D, STAT = {}, []                # STAT: je Wort die Bildpunkte, die auf einem Kopf, Vorzeichen oder anderen Wort liegen


def grundlinie(c):
    return UNTEN.get(c, 1.0)


def grundlinie_wort(t):
    """Grundlinie eines ganzen Wortes als Anteil seiner Höhe, aus Ober- und Unterlängen geschätzt."""
    if t in ("semp", "pizz"):                                    # Bruckners p hat hier kaum Unterlänge
        return .74
    if DYN.fullmatch(t):
        return .5 if set(t) <= {"p"} else .66
    oben, unten = 1.9 if re.search("[bdfhkltA-ZÄÖÜ]", t) else 1.0, .9 if re.search("[pgqyj]", t) else 0
    return oben / (oben + unten)


def schluessel(t):
    return t.strip().strip(".:,; ")


def teile(t):
    """Text -> zu zeichnende Wörter. Ziffern (Generalbass, Fingersatz) und einzelne Sonderzeichen bleiben weg."""
    t = "".join(SMUFL.get(f"{ord(c):04X}", " ") if 0xE000 <= ord(c) <= 0xF8FF else c for c in t)
    out = []
    for w in t.split():
        k = schluessel(w)
        if re.fullmatch(r"[A-Za-zÀ-ÿ'’.\-]{2,24}", k) or k in ("a", "e", "p", "f", "à", "A"):
            out.append(w if re.fullmatch(r"[A-Za-zÀ-ÿ'’.\-]+[.:,]?", w) else k)
    return out if any(len(schluessel(w)) > 1 or schluessel(w) in "pf" for w in out) else []


def laden():
    if not D:
        D.update(pickle.loads((Path(__file__).parent / "out" / "worte.pkl").read_bytes()))
    return D


def bild(g):
    return cv2.imdecode(g[0], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255, g[1]


class Schreiber:
    """Alle Worte eines Bildes. hand: 'mpp:NN', 'omni:BUCH' oder 'bruckner'."""

    def __init__(self, hand, rng):
        laden()
        self.hand, self.rng = hand, rng
        self.art = "mpp" if hand.startswith("mpp") else "omni"
        self.vettern = sorted(h for h in D["wort"] if h.startswith(self.art) and h != hand)
        self.fremd = sorted(h for h in D["wort"] if h.startswith("mpp" if self.art == "omni" else "omni"))
        self.schrift = rng.choice([s for s in D["ersatz"] if (s in ("VLADIMIR", "FREESCPT", "RAGE")) == (self.art == "omni")])
        self.herkunft = {"eigen": 0, "gesetzt": 0, "verwandt": 0, "ersatz": 0}
        self.vertreter = {}

    def _ganz(self, haende, k):
        v = [h for h in haende if D["wort"].get(h, {}).get(k)]
        return self.rng.choice(D["wort"][self.rng.choice(v)][k]) if v else None

    def _buchstabe(self, c):
        """Eigener Buchstabe, sonst den ganzen Rest des Bildes von demselben Vertreter."""
        if c not in self.vertreter:
            eigen = D["buchstabe"].get(self.hand, {})
            if self.hand == "bruckner" and c in D["wort"]["bruckner"]:
                self.vertreter[c] = D["wort"]["bruckner"][c]
            elif eigen.get(c):
                self.vertreter[c] = eigen[c]
            else:
                v = [h for h in self.vettern if D["buchstabe"].get(h, {}).get(c)] or [h for h in self.fremd if D["buchstabe"].get(h, {}).get(c)]
                self.vertreter[c] = D["buchstabe"][self.rng.choice(v)][c] if v else None
        return self.vertreter[c] and self.rng.choice(self.vertreter[c])

    def wort(self, t):
        """-> (Deckung, Grundlinie in px von oben) bei 28,75 px je Zwischenraum"""
        k = schluessel(t)
        g = self._ganz([self.hand], k)
        if g is None and self.art == "omni" and self.hand != "bruckner" and DYN.fullmatch(k) and set(k) - set("pf"):
            g = self._ganz(self.vettern, k) or self._ganz(("mpp:03", "mpp:16", "mpp:23"), k)      # geschwungene heutige Hände passen zu den alten
        if g is not None:
            self.herkunft["eigen"] += 1
        elif DYN.fullmatch(k) and all(self._buchstabe(c) for c in k):
            self.herkunft["gesetzt"] += 1
            T = [bild(self._buchstabe(c)) for c in k]
            oben, unten = max(a.shape[0] * b for a, b in T), max(a.shape[0] * (1 - b) for a, b in T)
            breit = sum(a.shape[1] for a, _ in T)
            im, x = np.zeros((int(oben + unten) + 4, breit + 8), np.float32), 0
            for a, b in T:
                y = int(oben - a.shape[0] * b) + 1
                z = im[y:y + a.shape[0], x:x + a.shape[1]]
                np.maximum(z, a[:z.shape[0], :z.shape[1]], out=z)
                x += int(a.shape[1] * self.rng.uniform(.68, .85))
            return im[:, :x + T[-1][0].shape[1]], oben + 1
        else:
            g = self._ganz(self.vettern, k) or self._ganz(self.fremd, k)
            self.herkunft["verwandt" if g else "ersatz"] += 1
            g = g or D["ersatz"][self.schrift].get(t) or D["ersatz"][self.schrift].get(k)
            if g is None:
                return None
        a, b = bild(g)
        return a, b * a.shape[0]

    def zeile(self, text):
        """Mehrere Wörter auf einer Grundlinie -> (Deckung, Grundlinie) oder None"""
        T = [w for w in map(self.wort, teile(text)) if w]
        if not T:
            return None
        oben, unten = max(b for _, b in T), max(a.shape[0] - b for a, b in T)
        luecke = int(.75 * SRC)
        im, x = np.zeros((int(oben + unten) + 4, sum(a.shape[1] + luecke for a, _ in T)), np.float32), 0
        for a, b in T:
            y = int(oben - b) + 1
            z = im[y:y + a.shape[0], x:x + a.shape[1]]
            np.maximum(z, a[:z.shape[0], :z.shape[1]], out=z)
            x += a.shape[1] + luecke
        return im[:, :x - luecke], oben + 1


def ausweichen(h, a, grund, k, x, y):
    """Nächster Platz, an dem das Wort keine Noten verdeckt. Andere, schon gesetzte Worte zählen mit."""
    if h is None:
        return x, y
    m = cv2.resize(cv2.dilate((a > .3).astype(np.uint8), np.ones((9, 9), np.uint8)), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    n, best = max(int(m.sum()), 1), (1e9, x, y, None)
    for dy in np.arange(-3, 3.01, .25) * PX:
        for dx in np.arange(-3, 3.01, .5) * PX:
            x0, y0 = int(x + dx), int(y + dy - grund * k)
            if x0 < 0 or y0 < 0 or y0 + m.shape[0] >= h.shape[0] or x0 + m.shape[1] >= h.shape[1]:
                continue
            v = h[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m > 0]
            kosten = (v == 9).sum() / 20 + (v == 4).sum() / 45 + 1.5 * (v == 1).sum() / n + (abs(dy) + .7 * abs(dx)) / PX * .25
            if kosten < best[0]:
                best = (kosten, x + dx, y + dy, (x0, y0))
    if best[3]:
        x0, y0 = best[3]
        z = h[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        STAT.append(int((z[m > 0] == 9).sum()))
        z[m > 0] = 9
    return best[1], best[2]


def haken(hand, rng, nums, sp):
    """Für stil["text"] in render_page: zeichnet dynam, dir und tempo, sonst nichts."""
    s, dyn = Schreiber(hand, rng), []

    def f(pen, warp, tag, c, el, ox, oy):
        if c not in ("dynam", "dir", "tempo") or tag not in ("use", "text"):
            return False
        if tag == "use":
            x, y = nums(el.get("transform"))[:2]
            t = SMUFL.get((el.get("{http://www.w3.org/1999/xlink}href") or el.get("href"))[1:5], "")
            x, y = x + ox, y + oy
            dyn.append((x, y, len(t)))
            platz = 1e9
        else:
            t = " ".join("".join(el.itertext()).split())
            if el.get("x") is None or not t:
                return True
            x, y = float(el.get("x")) + ox, float(el.get("y")) + oy
            x += max([(1 + 1.2 * n) * sp for a, b, n in dyn if abs(a - x) < 1.5 * sp and abs(b - y) < 1.2 * sp], default=0)
            platz = 1.25 * len(t) * 1.15 * sp
        z = s.zeile(t)
        if z is None:
            return True
        a, grund = z
        k = min(1.0, max(platz / (a.shape[1] / SRC * sp), .72)) * rng.uniform(.9, 1.06)
        px, py = ausweichen(f.hindernis, a, grund, k * PX / SRC, *warp(x, y))
        pen.bild(a, px, py, k, 0, grund / a.shape[0], rng.gauss(.5, 1.4))
        return True
    f.schreiber, f.hindernis = s, None                           # render_page trägt hier ein, wo Noten stehen
    return f
