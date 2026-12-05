"""Bruckner-Hand, Schritt 2: Zeichen ausschneiden und Schreibgewohnheiten messen.

    .venv/bin/python prototype/bruckner_2_ausschneiden.py [--quelle awnmushs19478] [--baender 0] [--prozesse 10]
WAB 106, A-Wn Mus.Hs. 19478 (1879-1881). Lagen aus dem Detektor g1_v3 von gan-musicwriting, Bilder aus bands_dev_v1 (dort nur gelesen).
Schreibt out/bruckner/zeichen_QUELLE.pkl, varianz_QUELLE.json, bogen_QUELLE.jpg. Format wie zeichensatz_omniomr.pkl, ein "Buch" je Quelle.
Alles in Pixeln bei 28,75 px je Linienzwischenraum (S). Es gibt genug Vorlagen: im Zweifel wird ein Ausschnitt verworfen.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pfade import pfad  # noqa: E402
from zeichensatz_omniomr import AN_LINIE, SRC_SP as S, Ausschnitt  # noqa: E402

OUT = Path(__file__).parent / "out" / "bruckner"
GAN = pfad("BRUCKNER_BAENDER")
LAUF = pfad("BRUCKNER_LAGEN")
SICHER = defaultdict(lambda: .6, noteheadBlack=.85, noteheadHalf=.85, stem=.75, beam=.75, legerLine=.6, augmentationDot=.6,
                     accidentalNatural=.75, rest8th=.75, restQuarter=.6, gClef=.5, fClef=.5, cClef=.4)
KOEPFE = ("noteheadBlack", "noteheadHalf", "noteheadWhole")
ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(n) | 1, int(n) | 1))  # noqa: E731


class Band:
    def __init__(self, bild, d, r):
        im = cv2.imread(str(bild))
        f = S / d
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0]
        klein = cv2.resize(L, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
        papier = cv2.resize(cv2.GaussianBlur(cv2.medianBlur(klein, 31), (0, 0), 5), L.shape[::-1])
        self.D = papier.astype(np.float32) - L
        k = f / float(r["input"]["scale_factor"])
        n = r["classes"]
        self.Z = [(n[str(l)], s, *(v * k for v in b)) for b, s, l in zip(r["boxes"], r["scores"], r["labels"])]
        self.Z = [z for z in self.Z if z[1] >= SICHER[z[0]] * .75]
        kern = [self.D[int((z[3] + z[5]) / 2), int((z[2] + z[4]) / 2)] for z in self.Z if z[0] == "noteheadBlack" and z[1] > .8
                and 0 < (z[3] + z[5]) / 2 < self.D.shape[0] and 0 < (z[2] + z[4]) / 2 < self.D.shape[1]]
        self.tinte = float(np.median(kern)) if len(kern) > 5 else 0
        # Notenlinien: lange waagrechte, blasse Striche
        w = cv2.morphologyEx(self.D, cv2.MORPH_OPEN, np.ones((1, int(2.5 * S)), np.uint8))
        w = w[(w > 8) & (w < .6 * self.tinte)]
        self.linie = float(np.percentile(w, 75)) if len(w) > 500 else .25 * self.tinte
        a0, a1 = self.linie * 1.4, max(.62 * self.tinte, self.linie * 1.9, 1)
        self.A = np.clip((self.D - a0) / (a1 - a0), 0, 1)         # Deckung der Tinte ohne Papier und Notenlinien
        self.B = self.A > .3
        self.T = np.clip((self.D - a0 * .8) / max(.95 * self.tinte - a0 * .8, 1), 0, 1)     # fürs Zeichnen: feine Striche bleiben blass
        self.H, self.W = self.A.shape

    def feld(self, b, rand):
        x0, y0, x1, y1 = (int(round(v)) for v in (b[0] - rand, b[1] - rand, b[2] + rand, b[3] + rand))
        return None if x0 < 0 or y0 < 0 or x1 >= self.W or y1 >= self.H else (x0, y0, x1, y1)

    def linien(self, x, y):
        """y der fünf Notenlinien bei x, Zeile nächst y; None, wenn der Kamm nicht klar sitzt."""
        xa, xb = int(max(x - 2.5 * S, 0)), int(min(x + 2.5 * S, self.W))
        ya, yb = int(max(y - 5 * S, 0)), int(min(y + 5 * S, self.H))
        p = np.where(self.D[ya:yb, xa:xb] < 1.6 * self.linie, self.D[ya:yb, xa:xb], 0)
        p = np.clip(np.median(p, 1), 0, self.linie)
        if len(p) < 6 * S:
            return None
        best = (0, None)
        for ab in np.arange(.94, 1.06, .02) * S:
            for o in range(0, int(len(p) - 4 * ab)):
                v = sum(p[int(round(o + k * ab))] for k in range(5)) / 5 - sum(p[min(int(round(o + (k + .5) * ab)), len(p) - 1)] for k in range(-1, 5)) / 6
                v -= .05 * abs(o + 2 * ab + ya - y) / S
                if v > best[0]:
                    best = (v, [ya + o + k * ab for k in range(5)])
        return best[1] if best[0] > .5 * self.linie else None


def gerade(x, y, tol, n=60, rng=None):
    """Robuste Ausgleichsgerade y(x): -> Koeffizienten, Maske der passenden Punkte."""
    rng = rng or np.random.default_rng(0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = np.zeros(len(x), bool)
    for _ in range(n):
        i, j = rng.choice(len(x), 2, replace=False)
        if abs(x[i] - x[j]) < .2 * np.ptp(x):
            continue
        m = (y[j] - y[i]) / (x[j] - x[i])
        ok = np.abs(y - y[i] - m * (x - x[i])) < tol
        if ok.sum() > best.sum():
            best = ok
    return (np.polyfit(x[best], y[best], 1), best) if best.sum() > 3 else (None, best)


def laeufe(v):
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def strich(B, senkrecht, dmin, dmax):
    """Ein Federstrich in der Maske: je Schnitt der Lauf passender Dicke nächst der Ausgleichsgeraden.
    -> (Gerade, erster Schnitt, letzter Schnitt, halbe Dicke je Schnitt) oder None"""
    if senkrecht:
        B = B.T
    n = B.shape[1]
    P = [(x, (a + b - 1) / 2, b - a) for x in range(n) for a, b in laeufe(B[:, x]) if dmin <= b - a <= dmax]
    if len(P) < .6 * n:
        return None
    x, y, t = map(np.array, zip(*P))
    k, ok = gerade(x, y, .1 * S + .02 * n)
    if k is None:
        return None
    sch = sorted(set(x[ok]))
    if len(sch) < .65 * n:
        return None
    a, b = sch[0], sch[-1]
    dick = np.interp(np.arange(n), x[ok], t[ok])
    dick = cv2.blur(dick.reshape(1, -1).astype(np.float32), (9, 1))[0]
    return k, a, b, dick / 2


def schnitt_strich(A, s, senkrecht, rand=1.5):
    if senkrecht:
        A = A.T
    k, a, b, h = s
    yy = np.arange(A.shape[0])[:, None]
    xx = np.arange(A.shape[1])[None]
    m = (np.abs(yy - np.polyval(k, xx)) <= h[None] + rand) & (xx >= a) & (xx <= b)
    R = np.where(m, A, 0)
    # Kreuzende Striche haben die Deckung 1 schon; nichts weiter zu tun
    p, q = (float(a), float(np.polyval(k, a))), (float(b), float(np.polyval(k, b)))
    return (R.T, p[::-1], q[::-1]) if senkrecht else (R, p, q)


def zu(b, x, y, A, ux, uy, p=None, q=None):
    A = np.where(A > .02, b.T[y:y + A.shape[0], x:x + A.shape[1]], 0)
    return Ausschnitt((np.clip(A, 0, 1) * 255).astype(np.uint8), (ux, uy), p, q)


def zuschneiden(A):
    yy, xx = np.nonzero(A > .15)
    return xx.min(), yy.min(), xx.max() + 1, yy.max() + 1


def band(auftrag):
    bild, d, r = auftrag
    G, M, weg = defaultdict(list), defaultdict(list), Counter()
    b = Band(bild, d, r)
    if b.tinte < 60 or b.linie > .5 * b.tinte:
        return G, M, Counter(Band_zu_blass=1)
    Z = defaultdict(list)
    for z in b.Z:
        Z[z[0]].append(z)
    sicher = lambda z: z[1] >= SICHER[z[0]]  # noqa: E731
    koepfe = []                             # (Klasse, Maske-Feld, cx, cy, breite, höhe)
    for c in KOEPFE:
        for z in Z[c]:
            f = b.feld(z[2:], .35 * S)
            if not f:
                continue
            x0, y0, x1, y1 = f
            B = b.B[y0:y1, x0:x1].astype(np.uint8)
            if c != "noteheadBlack":
                # Bruckner schreibt hohle Köpfe oft als zwei getrennte Striche, oben Bogen, unten Strich: alle Tinte im Kasten nehmen
                r_ = int(.35 * S) - 2
                A = np.zeros_like(b.A[y0:y1, x0:x1])
                A[r_:-r_, r_:-r_] = b.A[y0:y1, x0:x1][r_:-r_, r_:-r_]
                n, lab, st, _ = cv2.connectedComponentsWithStats((A > .15).astype(np.uint8))
                gut = [j for j in range(1, n) if A[lab == j].max() > .75 and st[j, 4] > .02 * S * S]
                if not gut:
                    continue
                A = np.where(cv2.dilate(np.isin(lab, gut).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, A, 0)
                xa, ya, xb, yb = zuschneiden(A)
                w, h = (xb - xa) / S, (yb - ya) / S
                k = dict(c=c, x=x0 + (xa + xb) / 2, y=y0 + (ya + yb) / 2, w=w, h=h, s=z[1])
                koepfe.append(k)
                C = A[ya:yb, xa:xb]
                mitte = C[:, int(.25 * C.shape[1]):int(.75 * C.shape[1])]
                zeilen = mitte.max(1) if mitte.size else np.ones(1)
                loch = C[int(.3 * C.shape[0]):int(.7 * C.shape[0]), int(.25 * C.shape[1]):int(.7 * C.shape[1])]
                leger = any(l[2] < k["x"] + .9 * S and l[4] > k["x"] - .9 * S and abs((l[3] + l[5]) / 2 - k["y"]) < .6 * S for l in Z["legerLine"])
                voll_ = (C.max(0) > .4).mean()                  # Spalten mit Tinte
                if not sicher(z) or leger or not (.75 < w < 1.9 and .6 < h < 1.35) or not loch.size or (loch > .4).mean() > .35 or voll_ < .9 \
                        or (zeilen[:len(zeilen) // 3 + 1].max() < .5) or (zeilen[-(len(zeilen) // 3 + 1):].max() < .5):
                    weg[c + " verworfen"] += 1
                    continue
                G["smufl::noteheadWhole"].append(zu(b, x0 + xa, y0 + ya, C, .5, .5))
                continue
            voll = B.copy()
            o = cv2.morphologyEx(voll, cv2.MORPH_OPEN, ell(.3 * S))
            n, lab, st, ce = cv2.connectedComponentsWithStats(o)
            if n < 2:
                weg[c + " nichts übrig"] += 1
                continue
            m = np.array([(x1 - x0) / 2, (y1 - y0) / 2])
            i = 1 + int(np.argmin([np.linalg.norm(ce[j] - m) - .002 * st[j, 4] for j in range(1, n)]))
            kern = cv2.dilate((lab == i).astype(np.uint8), ell(.12 * S))
            A = np.where(kern > 0, b.A[y0:y1, x0:x1], 0)
            if A.max() < .5:
                continue
            xa, ya, xb, yb = zuschneiden(A)
            w, h = (xb - xa) / S, (yb - ya) / S
            k = dict(c=c, x=x0 + (xa + xb) / 2, y=y0 + (ya + yb) / 2, w=w, h=h, s=z[1])
            koepfe.append(k)
            leger = any(l[2] < k["x"] + .9 * S and l[4] > k["x"] - .9 * S and abs((l[3] + l[5]) / 2 - k["y"]) < .45 * S for l in Z["legerLine"])
            if not sicher(z) or leger or not (.4 < w < 1.4 and .3 < h < 1.15) or xa < 2 or ya < 2 or xb > x1 - x0 - 2 or yb > y1 - y0 - 2:
                weg[c + " verworfen"] += 1
                continue
            G["smufl::noteheadBlack" if c == "noteheadBlack" else "smufl::noteheadWhole"].append(zu(b, x0 + xa, y0 + ya, A[ya:yb, xa:xb], .5, .5))
            M["kopf_breite"].append(w), M["kopf_hoehe"].append(h)
            if random.random() < .3 and (ls := b.linien(k["x"], k["y"])) and ls[0] - .3 * S < k["y"] < ls[4] + .3 * S:
                halb = (k["y"] - ls[0]) / (ls[1] - ls[0]) * 2
                M["kopf_lage"].append((halb - round(halb)) / 2)
    # Hälse
    haelse = []
    for z in Z["stem"]:
        f = b.feld(z[2:], .1 * S)
        if not f or f[3] - f[1] < 1.3 * S or f[2] - f[0] > 2 * S or f[2] - f[0] < 3:
            continue
        x0, y0, x1, y1 = f
        s = strich(b.B[y0:y1, x0:x1], True, 1, .3 * S)
        if not s:
            weg["Hals unklar"] += 1
            continue
        A, p, q = schnitt_strich(b.A[y0:y1, x0:x1], s, True)
        h = dict(k=s[0], x0=x0, y0=y0, oben=y0 + s[1], unten=y0 + s[2], x=lambda y, s=s, x0=x0, y0=y0: x0 + float(np.polyval(s[0], y - y0)), s=z[1])
        haelse.append(h)
        if not sicher(z) or s[2] - s[1] < 1.4 * S:
            continue
        xa, ya, xb, yb = zuschneiden(A) if A.max() > .3 else (0, 0, 0, 0)
        C = A[ya:yb, xa:xb]
        if yb - ya < 1.4 * S or xb - xa > 1.2 * S or (C.max(1) > .25).mean() < .95:
            weg["Hals lückig"] += 1
            continue
        G["smufl::stem"].append(zu(b, x0 + xa, y0 + ya, C, .5, .5, (p[0] - xa, p[1] - ya), (q[0] - xa, q[1] - ya)))
    # Hals und Kopf
    gebalkt = lambda x, y: any(v[2] - .3 * S < x < v[4] + .3 * S and v[3] - .4 * S < y < v[5] + .4 * S for v in Z["beam"] + Z["flag8thUp"] + Z["flag8thDown"]  # noqa: E731
                               + Z["flag16thUp"] + Z["flag16thDown"])
    for h in haelse:
        nah = [k for k in koepfe if abs(h["x"](k["y"]) - k["x"]) < .95 * S and h["oben"] - .8 * S < k["y"] < h["unten"] + .8 * S]
        M["hals_neigung"].append(-math.degrees(math.atan(h["k"][0])))
        if len(nah) != 1 or nah[0]["s"] < .7:
            continue
        k = nah[0]
        hoch = (h["oben"] + h["unten"]) / 2 < k["y"]
        spitze = h["oben"] if hoch else h["unten"]
        if abs(k["y"] - spitze) < 1.2 * S:
            continue
        x = h["x"](k["y"])
        art = "" if k["c"] == "noteheadBlack" else "_halb"
        M[("hals_ort_auf" if hoch else "hals_ort_ab") + art].append((x - k["x"]) / S)
        M["hals_ansatz"].append(((k["y"] - h["unten"]) if hoch else (h["oben"] - k["y"])) / S)
        if not gebalkt(h["x"](spitze), spitze):
            M["hals_laenge"].append(abs(k["y"] - spitze) / S)
    # Balken und Hilfslinien
    for c, lab, dmin, dmax, lmin, lmax in (("beam", "smashcima::beam", .1, .62, 1.4, 30), ("legerLine", "smashcima::legerLine", .05, .3, .7, 2.4)):
        for z in Z[c]:
            f = b.feld(z[2:], .06 * S)
            if not f or not sicher(z) or not lmin * S < f[2] - f[0] < lmax * S:
                continue
            x0, y0, x1, y1 = f
            if c == "beam" and any(o is not z and o[2] < x1 and o[4] > x0 and abs((o[3] + o[5]) / 2 - (z[3] + z[5]) / 2) < 1.3 * S for o in Z["beam"]):
                weg["Balken mehrfach"] += 1
                continue
            s = strich(b.B[y0:y1, x0:x1], False, max(dmin * S, 1), dmax * S)
            if not s:
                weg[c + " unklar"] += 1
                continue
            A, p, q = schnitt_strich(b.A[y0:y1, x0:x1], s, False)
            if A.max() < .5:
                continue
            xa, ya, xb, yb = zuschneiden(A)
            C = A[ya:yb, xa:xb]
            if (C.max(0) > .4).mean() < .97 or xb - xa < lmin * S:
                weg[c + " lückig"] += 1
                continue
            G[lab].append(zu(b, x0 + xa, y0 + ya, C, .5, .5, (p[0] - xa, p[1] - ya), (q[0] - xa, q[1] - ya)))
            if c == "beam":
                M["balken_dicke"].append(float(np.median(s[3]) * 2 * math.cos(math.atan(s[0][0]))) / S)
                M["balken_steigung"].append(math.degrees(math.atan(s[0][0])))
    # Zeichen, die für sich stehen
    GR = {"accidentalSharp": (1.1, 3.6, .5, 2), "accidentalFlat": (1, 3.4, .3, 1.5), "accidentalNatural": (1.1, 4.2, .3, 1.5), "gClef": (3.2, 9, 1.2, 4.5),
          "fClef": (1.8, 5, 1.2, 4.2), "cClef": (2.5, 5, .8, 3.5), "augmentationDot": (.1, .55, .1, .6), "restQuarter": (.5, 3.6, .4, 2.2), "rest8th": (.8, 3.2, .4, 2),
          "rest16th": (1, 4, .5, 2.4), "restWhole": (.15, .9, .7, 4.4), "restHalf": (.15, .9, .6, 3.2)}
    for c, (h0, h1, w0, w1) in GR.items():
        for z in Z[c]:
            f = b.feld(z[2:], .5 * S)
            if not f or not sicher(z):
                continue
            x0, y0, x1, y1 = f
            B = b.B[y0:y1, x0:x1].astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(B, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
            r_ = int(.5 * S)
            innen = np.zeros_like(B)
            innen[r_:-r_, r_:-r_] = 1
            m = np.zeros_like(B)
            schlecht = False
            for j in range(1, n):
                t = lab == j
                an = (t & (innen > 0)).sum() / t.sum()
                if an > .75:
                    m |= t.astype(np.uint8)
                elif an > .12 and t.sum() > .05 * S * S:      # hängt mit einem Nachbarn zusammen
                    schlecht = True
            if schlecht or not m.any():
                weg[c + " hängt an"] += 1
                continue
            A = np.where(cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0, b.A[y0:y1, x0:x1], 0)
            xa, ya, xb, yb = zuschneiden(A)
            blass = (A > .12) & (cv2.dilate((A > .6).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
            nn, _, st2, _ = cv2.connectedComponentsWithStats((A > .3).astype(np.uint8))
            if blass.sum() > .05 * (A > .12).sum() or nn > 1 and st2[1:, 4].max() < .9 * st2[1:, 4].sum() and c not in ("fClef", "cClef"):
                weg[c + " unsauber"] += 1
                continue
            if not (h0 * S < yb - ya < h1 * S and w0 * S < xb - xa < w1 * S):
                weg[c + " Größe"] += 1
                continue
            C, cx, cy, ux, uy = A[ya:yb, xa:xb], x0 + (xa + xb) / 2, y0 + (ya + yb) / 2, .5, .5
            if c.startswith("accidental"):
                k = min((k for k in koepfe if 0 < k["x"] - cx < 2.6 * S and y0 + ya - .2 * S < k["y"] < y0 + yb + .2 * S), key=lambda k: k["x"], default=None)
                if k is None:
                    weg[c + " ohne Kopf"] += 1
                    continue
                uy = (k["y"] - y0 - ya) / (yb - ya)
                if not .2 < uy < .95:
                    continue
                M["vorz_abstand"].append((k["x"] - k["w"] * S / 2 - x0 - xb) / S)
                M["vorz_hoehe_" + c[10:].lower()].append((yb - ya) / S)
            elif c == "augmentationDot":
                k = max((k for k in koepfe if 0 < cx - k["x"] < 2 * S and abs(cy - k["y"]) < .8 * S), key=lambda k: k["x"], default=None)
                if k:
                    M["punkt_dx"].append((cx - k["x"]) / S - k["w"] / 2), M["punkt_dy"].append((cy - k["y"]) / S)
            elif c in AN_LINIE:
                ls = b.linien(cx, cy)
                if not ls:
                    weg[c + " ohne Linien"] += 1
                    continue
                uy = (ls[AN_LINIE[c]] - y0 - ya) / (yb - ya)
                if c in ("restWhole", "restHalf") and abs(cy - ls[AN_LINIE[c]] - (.2 if c == "restWhole" else -.2) * S) > .42 * S:
                    weg[c + " falsche Linie"] += 1
                    continue
                if not (-.6 < uy < 1.6 if c not in ("restWhole", "restHalf") else -1.5 < uy < 2.5):
                    weg[c + " falsche Höhe"] += 1
                    continue
            G["smufl::" + c].append(zu(b, x0 + xa, y0 + ya, C, ux, uy))
    # Fähnchen: alles im Kasten rechts vom Hals
    for c in ("flag8thUp", "flag8thDown"):
        auf = c.endswith("Up")
        for z in Z[c]:
            f = b.feld(z[2:], .15 * S)
            if not f or not sicher(z):
                continue
            x0, y0, x1, y1 = f
            h = min((h for h in haelse if -.3 * S < h["x"]((y0 + y1) / 2) - x0 < .9 * S and h["oben"] < y1 and h["unten"] > y0),
                    key=lambda h: abs(h["x"]((y0 + y1) / 2) - x0), default=None)
            if h is None:
                weg[c + " ohne Hals"] += 1
                continue
            yy = np.arange(y0, y1)
            hx = np.array([h["x"](y) for y in yy])[:, None] - x0
            A = np.where(np.arange(x1 - x0)[None] > hx + .02 * S, b.A[y0:y1, x0:x1], 0)
            n, lab, st, _ = cv2.connectedComponentsWithStats((A > .3).astype(np.uint8))
            if n < 2:
                continue
            j = 1 + int(np.argmax(st[1:, 4]))
            if st[j, 4] < .12 * S * S or st[j, 4] < .85 * st[1:, 4].sum():
                weg[c + " zerrissen"] += 1
                continue
            A = np.where(cv2.dilate((lab == j).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, A, 0)
            xa, ya, xb, yb = zuschneiden(A)
            y = h["oben"] if auf else h["unten"]
            ux, uy = (h["x"](y) - x0 - xa) / (xb - xa), (y - y0 - ya) / (yb - ya)
            if (((A > .12) & (A < .45)).sum() > .35 * (A > .12).sum()) or not (-.35 < uy < .3 if auf else .6 < uy < 1.35):
                weg[c + " unsauber"] += 1
                continue
            if any(abs(k["x"] - cx_) < .6 * S and abs(k["y"] - cy_) < .6 * S for k in koepfe for cx_, cy_ in [(x0 + (xa + xb) / 2, y0 + (ya + yb) / 2)]) \
                    or not (.5 * S < yb - ya < 3.5 * S and .3 * S < xb - xa < 2.2 * S and -.5 < ux < .4 and -.6 < uy < 1.6):
                weg[c + " verworfen"] += 1
                continue
            G["smufl::" + c].append(zu(b, x0 + xa, y0 + ya, A[ya:yb, xa:xb], ux, uy))
    for k in Z["barlineSingle"]:
        f = b.feld(k[2:], .1 * S)
        if f and sicher(k) and f[3] - f[1] > 2.5 * S and (s := strich(b.B[f[1]:f[3], f[0]:f[2]], True, 1, .3 * S)):
            M["taktstrich_neigung"].append(-math.degrees(math.atan(s[0][0])))
    return G, M, weg


def doppelt(G, rng, n=400):
    """Sechzehntelfähnchen: Bruckner setzt zwei einzelne Striche untereinander an den Hals."""
    for r, vz in (("Up", 1), ("Down", -1)):
        v = G.get("smufl::flag8th" + r, [])
        if len(v) < 8:
            continue
        for _ in range(min(n, 3 * len(v))):
            T = []
            for k, a in enumerate(rng.sample(v, 2)):
                A = a.unpack().sprites[0].bitmap[..., 3]
                T.append((A, -a.o[0] * A.shape[1], -a.o[1] * A.shape[0] + vz * k * rng.uniform(.6, .85) * S))
            x0, y0 = min(t[1] for t in T), min(t[2] for t in T)
            w, h = (int(max(t[1 + i] + t[0].shape[1 - i] for t in T) - (x0, y0)[i]) + 2 for i in (0, 1))
            C = np.zeros((h, w), np.uint8)
            for A, x, y in T:
                x, y = int(x - x0), int(y - y0)
                C[y:y + A.shape[0], x:x + A.shape[1]] = np.maximum(C[y:y + A.shape[0], x:x + A.shape[1]], A)
            G["smufl::flag16th" + r].append(Ausschnitt(C, (-x0 / w, -y0 / h)))


def bogen(G, datei, n=26):
    rng, R = random.Random(1), []
    for l in sorted(G, key=lambda l: -len(G[l])):
        r = np.full((150, 170 + n * 62, 3), 255, np.uint8)
        cv2.putText(r, l.split("::")[1][:17], (4, 60), 0, .5, (0, 0, 0), 1)
        cv2.putText(r, str(len(G[l])), (4, 85), 0, .55, (0, 0, 200), 1)
        for i, a in enumerate(rng.sample(G[l], min(n, len(G[l])))):
            A = a.unpack().sprites[0].bitmap[..., 3][:146, :58]
            y, x = (150 - A.shape[0]) // 2, 170 + i * 62
            r[y:y + A.shape[0], x:x + A.shape[1]] = (255 - A)[..., None]
        R.append(r)
    cv2.imwrite(str(datei), np.vstack(R), [1, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quelle", default="awnmushs19478")
    ap.add_argument("--baender", type=int, default=0)
    ap.add_argument("--prozesse", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {r["band_path"]: r for r in csv.DictReader(open(GAN / "bands.csv")) if r["source_id"] == a.quelle}
    J = []
    for z in open(LAUF / "infer_dev.jsonl"):
        if f'"{a.quelle}"' in z[:1200]:
            r = json.loads(z)
            i = r["input"]
            J.append((GAN / "images" / i["band_path"], float(i["d_orig"]), r))
    assert J and len(J) <= len(meta)
    if a.baender:
        J = random.Random(2).sample(J, a.baender)
    G, M, weg = defaultdict(list), defaultdict(list), Counter()
    with mp.Pool(a.prozesse) as p:
        for g, m, w in p.imap(band, J):
            for k, v in g.items():
                G[k] += v
            for k, v in m.items():
                M[k] += v
            weg += w
    doppelt(G, random.Random(3))
    (OUT / f"zeichen_{a.quelle}.pkl").write_bytes(pickle.dumps(dict(G)))
    (OUT / f"varianz_{a.quelle}.json").write_text(json.dumps({k: [round(float(x), 3) for x in v] for k, v in M.items()}))
    bogen(G, OUT / f"bogen_{a.quelle}.jpg")
    print(len(J), "Bänder", {k.split("::")[1]: len(v) for k, v in sorted(G.items(), key=lambda t: -len(t[1]))})
    print("verworfen", weg.most_common(30))
    for k, v in sorted(M.items()):
        print(f"{k:22s} n={len(v):6d}  Median {np.median(v):6.2f}  16-84 % {np.percentile(v, 16):6.2f} {np.percentile(v, 84):6.2f}")


if __name__ == "__main__":
    main()
