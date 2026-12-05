"""Handschriftliche Dynamik und Vortragsworte sammeln -> out/worte.pkl. Einmal auf dem Host laufen lassen.

    .venv/bin/python prototype/worte_bauen.py
Quellen: MUSCIMA++ (heutige Hände, Buchstaben und ganze Wörter), UFAL.OmniOMR (historisch, nur Trainingsseiten), WAB 106 (Bruckner, aus
bruckner_6_dynamik.py von Hand ausgewählt). Was keine Vorlage hat, kommt als fertiges Bild aus Computer-Schreibschriften.
Aufbau: {"wort": {Hand: {Wort: [Bild]}}, "buchstabe": {Hand: {Zeichen: [Bild]}}, "ersatz": {Schrift: {Wort: Bild}}, "zeichen": {...}}
Ein Bild ist (PNG, Grundlinie als Anteil der Höhe), 28,75 px je Linienzwischenraum.
"""
import json
import multiprocessing as mp
import pickle
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import worte as W  # noqa: E402
from pfade import pfad  # noqa: E402
from zeichensatz_omniomr import MC, POOL, SRC_SP  # noqa: E402

OUT = Path(__file__).parent / "out"
MPP = Path.home() / ".cache/smashcima/assets/MuscimaPP/v1.0/data/cropobjects_withstaff"
POOLS = [pfad("POOLS") / p / "xml" for p in ("openscore_v4", "capella_v4")]
SCHRIFTEN = {"alt": ("VLADIMIR", "FREESCPT", "RAGE"), "neu": ("BRADHITC", "segoesc", "Inkfree", "MISTRAL")}
GROSS = {"VLADIMIR": 2.7, "FREESCPT": 2.5, "RAGE": 2.5, "BRADHITC": 2.2, "segoesc": 1.8, "Inkfree": 2.1, "MISTRAL": 2.5}     # Schriftgrad in Zwischenräumen

# Nummern aus dynamik_kandidaten.pkl, am Blatt ausgewählt (2026-12-04)
BRUCKNER = {
    "p": (11524, 8392, 11589, 35, 11575, 9801, 5688, 8383, 4002, 10813, 7714, 8227, 8993, 10506, 11854, 8216, 8119, 10111, 9673, 9392, 10158, 11294, 10057, 12363,
          9830, 12368, 8786, 8756, 3744, 7948, 6440, 9005, 5812, 9961, 10197, 9381, 9058, 11247, 10974, 12837, 9129, 5429, 3678, 1032, 862, 11476, 11308, 1955, 10984),
    "pp": (10073, 6704, 7165, 8510, 9084, 11467, 3421, 9799, 12497, 3837, 3443, 6681, 5031, 9772, 8502, 7898, 714, 6708, 9101, 3823, 12063, 3850, 6759, 1894, 70,
           5620, 4525, 11538, 12759, 10919, 4026, 4651, 9037, 2226, 6414, 6726, 4636, 7116, 8465, 8532, 10721, 9658, 7135, 7923, 11341, 7963),
    "ppp": (219, 9085, 8172, 12422, 12394, 2093, 2064, 3230, 11320, 1900, 2058, 11788),
    "f": (6847, 8107, 6748, 4453, 7818, 2298, 6543, 7985, 6746, 5537, 5692, 4619, 8507, 1878, 7902, 1540, 1057, 2121, 12369, 3018, 8111, 8168, 144, 2066, 2018, 4567),
    "ff": (23609, 10387, 1821, 9476, 9271), "mf": (11440,),
    "cresc": (8557, 8713, 1162, 11762, 8759, 9027, 8503, 8821, 11448, 10164, 11441, 8539),
    "dim": (4763, 11483, 9684, 8964, 1031, 4781, 8866, 4769, 11427, 9983, 11478, 9626),
    "semp": (8526, 2566, 10297, 10678, 8513, 8614, 12364, 5114, 1130, 8492, 8572, 8535, 7811, 8401, 8524),
    "s": (8991, 1768),
    "pizz": (995, 7784, 7932, 10277, 10151, 8153, 7779, 7965, 7788), "arco": (10388, 4255), "marc": (4083, 10972, 7832)}
ZEICHEN = {
    "akzent": (2625, 10337, 3748, 2611, 2612, 10102, 10553, 12878, 7472, 1557, 12807, 7793, 10680, 2656, 12913, 10684, 10552, 2716, 1465, 3733, 3787, 8282, 10449, 11480,
               3772, 13032, 1552, 10635, 7773, 1536, 1648, 12901, 12591, 10570, 10577, 4258, 10132, 10568, 2837, 10410, 12434, 12717, 12737, 6523, 336, 1355, 3832, 1601),
    "keil": (8640, 10875, 2657, 12928, 10189, 10439, 2847, 10100, 8433, 10547, 10246, 11055, 10793, 10668, 8652, 12614, 8441, 10340, 8418, 10563, 10548, 10889, 10842,
             8410, 10573, 10091, 10445, 2846, 8654, 10542, 2610, 10437, 10744, 10562, 10550, 11058, 10545),
    "3": (1154, 3107, 1073, 1650, 3569, 797, 13100, 3398, 2434, 932, 2186, 3491, 3409, 630, 1178, 3407, 1151, 679, 3008, 3369, 728, 2828, 2688, 2398, 910, 701, 3688,
          891, 3579, 6486, 3234, 599, 3179, 3598, 2744, 1262, 2874, 7164, 698, 2174, 821, 1855, 852, 974, 1245, 641, 3322, 1091, 682, 7224, 3686)}


# am Blatt gesichtet: verstümmelt, gestrichen oder falsch beschriftet (Buch, Wort, Nummern); None = alle
KAPUTT = {("cc84", "pp"): (7,), ("7fe7", "for"): (2,), ("bf5e", "po"): (0,), ("8136", "mf"): (0,), ("cc84", "ff"): (1,), ("cc84", "rit"): None, ("cc84", "sfz"): None,
          ("cd12", "unis"): None, ("7fe7", "il"): None, ("7fe7", "piz"): None, ("cc84", "langsamer"): None}


def png(a):
    return cv2.imencode(".png", a)[1]


def muscima(f):
    """-> (Schreiber, [(Wort, Bild)], [(Buchstabe, Bild)])"""
    hand, O = f"mpp:{int(re.search(r'W-(\d+)', f.name)[1]):02d}", {}
    for o in ET.parse(f).getroot().iter("CropObject"):
        g = lambda t: o.findtext(t)  # noqa: E731
        O[g("Id")] = dict(k=g("ClassName") or g("MLClassName") or "", x=int(g("Left")), y=int(g("Top")), w=int(g("Width")), h=int(g("Height")),
                          m=g("Mask"), aus=(g("Outlinks") or "").split())

    def maske(o):
        v = np.concatenate([np.full(int(n), int(b), np.uint8) for b, n in (t.split(":") for t in o["m"].split())])
        return v.reshape(o["h"], o["w"])
    w, b = [], []
    for o in O.values():
        if o["k"] not in ("dynamics_text", "tempo_text", "other_text"):
            continue
        L = sorted((O[i] for i in o["aus"] if i in O and O[i]["k"].startswith("letter_")), key=lambda l: l["x"])
        if not L or any(l["k"] == "letter_other" for l in L):
            continue
        t = [l["k"][7:] for l in L]
        x0, y0 = min(l["x"] for l in L), min(l["y"] for l in L)
        im = np.zeros((max(l["y"] + l["h"] for l in L) - y0, max(l["x"] + l["w"] for l in L) - x0), np.uint8)
        for l in L:
            im[l["y"] - y0:l["y"] - y0 + l["h"], l["x"] - x0:l["x"] - x0 + l["w"]] |= maske(l) * 255
        grund = float(np.median([l["y"] - y0 + W.grundlinie(c) * l["h"] for c, l in zip(t, L)]))
        if max(l["x"] - k["x"] - k["w"] for k, l in zip(L, L[1:])) < 1.2 * SRC_SP if len(L) > 1 else True:          # sonst mehrere Wörter
            w.append(("".join(t), (png(im), grund / im.shape[0])))
        for c, l in zip(t, L):
            m = maske(l) * 255
            b.append((c, (png(m), float(np.clip((grund - (l["y"] - y0)) / l["h"], .3, 1.3)))))
    return hand, w, b


def omni(sid):
    from mung.io import read_nodes_from_file
    N = read_nodes_from_file(str(MC / sid / "transcription.mung"))
    img = cv2.cvtColor(cv2.imread(str(MC / sid / "image.jpg")), cv2.COLOR_BGR2LAB)[..., 0]
    by, sp, linien = {n.id: n for n in N}, [], np.zeros(img.shape, bool)
    for st in (n for n in N if n.class_name == "staff"):
        ls = sorted((by[i] for i in st.outlinks if i in by and by[i].class_name == "staffLine"), key=lambda n: n.top + n.height / 2)
        if len(ls) == 5:
            sp.append((ls[4].top + ls[4].height / 2 - ls[0].top - ls[0].height / 2) / 4)
        for l in ls:
            if l.mask is not None:
                linien[l.top:l.bottom, l.left:l.right] |= l.mask.astype(bool)
    if not sp:
        return "omni:" + sid.split("_")[0], [], []
    f, w, b = SRC_SP / float(np.median(sp)), [], []
    for n in N:
        t = (n.data or {}).get("text_transcription") if n.class_name in ("dynamicsText", "dynamicCrescendo", "dynamicDiminuendo", "tempoATempo", "tempoText",
                                                                        "tempoRitardando", "interpretationText") else None
        einzel = {"dynamicPiano": "p", "dynamicForte": "f", "dynamicMezzo": "m"}.get(n.class_name)
        if not (t or einzel) or n.mask is None:
            continue
        a = img[n.top:n.bottom, n.left:n.right]
        u = img[max(n.top - 12, 0):n.bottom + 12, max(n.left - 12, 0):n.right + 12]
        s, _ = cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        tinte = (a <= s) & n.mask.astype(bool)
        frei = tinte & ~linien[n.top:n.bottom, n.left:n.right]
        tinte &= frei | cv2.dilate(frei.astype(np.uint8), np.ones((7, 1), np.uint8)).astype(bool)
        if tinte.mean() < .04:
            continue
        g = np.clip(cv2.resize(tinte.astype(np.float32) * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
        yy, xx = np.where(g > 100)
        if len(yy) < 30:
            continue
        g = g[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
        k = W.schluessel(t or einzel)
        if not .7 * SRC_SP < g.shape[0] < 5 * SRC_SP:
            continue
        (b if einzel else w).append((k, (png(g), W.grundlinie_wort(k))))
    return "omni:" + sid.split("_")[0], w, b


def ersatz(a):
    schrift, worte = a
    f, out = ImageFont.truetype(str(pfad("SCHRIFTEN") / f"{schrift}.{'ttf' if schrift[0] in 'sI' else 'TTF'}"), round(GROSS[schrift] * SRC_SP)), {}
    for t in worte:
        im = Image.new("L", (int(f.getlength(t)) + 80, 200))
        ImageDraw.Draw(im).text((40, 120), t, 255, f, anchor="ls")
        g = np.array(im)
        yy, xx = np.where(g > 60)
        if len(yy):
            out[t] = (png(g[yy.min():yy.max() + 1, xx.min():xx.max() + 1]), float((120 - yy.min()) / (np.ptp(yy) + 1)))
    return schrift, out


def worte_der_datei(f):
    return {t for d in ET.parse(f).getroot().iter("direction") for e in d.iter() if e.tag in ("words", "other-dynamics") for t in W.teile(e.text or "")}


def main():
    wort, buch = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    seiten = sorted({json.loads(z)["seite"] for z in open(POOL, encoding="utf-8") if '"omniomr"' in z and '"train"' in z})
    hand = [s for s in seiten if json.loads((MC / s / "metadata.json").read_text())["production"] == "handwritten"]
    with mp.Pool(6) as p:
        for h, w, b in [*p.map(muscima, sorted(MPP.glob("*.xml"))), *p.map(omni, hand)]:
            for t, g in w:
                wort[h][t if h[:3] == "omn" else W.schluessel(t)].append(g)
            for c, g in b:
                buch[h][c].append(g)
        alle = sorted(set().union(*p.imap_unordered(worte_der_datei, [f for d in POOLS for f in sorted(d.glob("*.musicxml"))], 64)))
        fertig = dict(p.map(ersatz, [(s, alle) for v in SCHRIFTEN.values() for s in v]))
    for (b, t), nr in KAPUTT.items():
        h, = [h for h in wort if h.startswith("omni:" + b)]
        wort[h][t] = [] if nr is None else [g for i, g in enumerate(wort[h][t]) if i not in nr]
    for v in buch.values():                                      # zu kleine s, z, r sind im Bild nur noch Punkte
        for c in "szr":
            v[c] = [g for g in v.get(c, []) if min(cv2.imdecode(g[0], 0).shape) >= 12 and cv2.imdecode(g[0], 0).shape[0] >= 18]
    K = pickle.loads((OUT / "bruckner/dynamik_kandidaten.pkl").read_bytes())
    for t, nr in BRUCKNER.items():
        wort["bruckner"][t] = [(K[i]["al"], W.grundlinie_wort(t)) for i in nr]
    D = {"wort": {h: dict(v) for h, v in wort.items()}, "buchstabe": {h: dict(v) for h, v in buch.items()}, "ersatz": fertig,
         "zeichen": {z: [K[i]["al"] for i in nr] for z, nr in ZEICHEN.items()}}
    (OUT / "worte.pkl").write_bytes(pickle.dumps(D))
    n = {a: sum(len(x) for h, v in wort.items() if h.startswith(a) for x in v.values()) for a in ("mpp", "omni", "bruckner")}
    print("Wörter", n, "| verschiedene Ersatzwörter", len(alle), "|", round((OUT / "worte.pkl").stat().st_size / 1e6, 1), "MB")
    for a in ("mpp", "omni"):
        c = Counter({t: 0 for t in ()})
        for h, v in wort.items():
            if h.startswith(a):
                c.update({t: len(x) for t, x in v.items()})
        print(a, c.most_common(25))


if __name__ == "__main__":
    main()
