"""Wie unregelmäßig schreiben echte Hände, wie unregelmäßig zeichnet der Prototyp?

    .venv/bin/python prototype/varianz_messen.py echt    -> out/varianz_echt.json   (MUSCIMA++, 140 Seiten, 50 Schreiber)
    .venv/bin/python prototype/varianz_messen.py unser DIR [n] -> out/varianz_unser.json  (Systeme aus DIR/kandidaten.json)
    .venv/bin/python prototype/varianz_messen.py vergleich
Alle Längen in Linienzwischenräumen, alle Winkel in Grad.
"""
import json
import math
import multiprocessing as mp
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "out"


def neigung(o):
    """Hauptachse einer Maske: Winkel gegen die Senkrechte (+ = nach rechts geneigt) und Enden."""
    yy, xx = np.nonzero(o.mask)
    xx, yy = xx + o.left, yy + o.top
    k = np.polyfit(yy, xx, 1)
    return -math.degrees(math.atan(k[0])), k


def steigung(o):
    yy, xx = np.nonzero(o.mask)
    k = np.polyfit(xx + o.left, yy + o.top, 1)
    return math.degrees(math.atan(k[0])), k


def seite(pfad):
    from muscima.io import parse_cropobject_list
    w = re.search(r"W-(\d+)", pfad.name)[1]
    return w, messen(parse_cropobject_list(str(pfad)))


def messen(O):
    by = {o.objid: o for o in O}
    M = defaultdict(list)

    def nach(o, *cls):
        return [by[i] for i in o.outlinks if i in by and by[i].clsname in cls]

    def linie_y(l, x):
        s = l.mask[:, min(max(int(x - l.left), 0), l.mask.shape[1] - 1)]
        return l.top + np.nonzero(s)[0].mean() if s.any() else None
    raum = {}
    for st in (o for o in O if o.clsname == "staff"):
        ls = sorted(nach(st, "staff_line"), key=lambda l: l.top + l.height / 2)
        if len(ls) == 5:
            raum[st.objid] = ((ls[4].top + ls[4].height / 2) - (ls[0].top + ls[0].height / 2)) / 4
    if not raum:
        return {}
    S = float(np.median(list(raum.values())))
    heads = [o for o in O if o.clsname in ("notehead-full", "notehead-empty")]
    an_hals, an_balken = defaultdict(list), defaultdict(list)
    for h in heads:
        cx, cy = h.left + h.width / 2, h.top + h.height / 2
        M["kopf_breite"].append(h.width / S)
        M["kopf_hoehe"].append(h.height / S)
        z = nach(h, "staff_line", "staff_space")
        # nur Köpfe, die auf einer der fünf Linien oder in einem Zwischenraum liegen
        if len(z) == 1:
            y = linie_y(z[0], cx)
            if y is not None and z[0].height < 2.5 * S:
                M["kopf_lage"].append((cy - y) / S)
        for s in nach(h, "stem"):
            an_hals[s.objid].append(h)
        for b in nach(h, "beam"):
            an_balken[b.objid].append(h)
        for d in nach(h, "duration-dot"):
            M["punkt_dx"].append((d.left + d.width / 2 - (h.left + h.width)) / S)
            M["punkt_dy"].append((d.top + d.height / 2 - cy) / S)
        for a in nach(h, "sharp", "flat", "natural"):
            M["vorz_abstand"].append((h.left - (a.left + a.width)) / S)
            M["vorz_hoehe_" + a.clsname].append(a.height / S)
    for s in (o for o in O if o.clsname == "stem"):
        hs = an_hals.get(s.objid, [])
        if s.height < 1.5 * S or not hs:
            continue
        w_, k = neigung(s)
        M["hals_neigung"].append(w_)
        bal = any(nach(h, "beam", "8th_flag", "16th_flag") for h in hs)
        if len(hs) == 1:
            h = hs[0]
            hoch = s.top + s.height / 2 < h.top + h.height / 2
            if not bal:
                M["hals_laenge"].append((h.top + h.height / 2 - s.top if hoch else s.top + s.height - h.top - h.height / 2) / S)
            x = np.polyval(k, h.top + h.height / 2)
            M["hals_luecke"].append(((x - (h.left + h.width)) if hoch else (h.left - x)) / S)
            # Hals gegen die Kopfmitte, + = rechts davon; Druck: aufwärts rechts, abwärts links
            M["hals_ort_auf" if hoch else "hals_ort_ab"].append((x - h.left - h.width / 2) / S)
            ende = s.top + s.height if hoch else s.top        # Halsende am Kopf gegen die Kopfmitte
            M["hals_ansatz"].append(((h.top + h.height / 2) - ende if hoch else ende - (h.top + h.height / 2)) / S)
    for b in (o for o in O if o.clsname == "beam"):
        hs = sorted(an_balken.get(b.objid, []), key=lambda h: h.left)
        if len(hs) < 2 or b.width < 1.5 * S:
            continue
        g, k = steigung(b)
        stems = [s for h in hs for s in nach(h, "stem")]
        if len(stems) < 2:
            continue
        xs = []
        for s in stems:
            if s.height > S:
                y = b.top + b.height / 2
                xs.append(np.polyval(neigung(s)[1], y))
        if len(xs) < 2:
            continue
        M["balken_ueberstand"] += [(min(xs) - b.left) / S, (b.left + b.width - max(xs)) / S]
        M["balken_dicke"].append(float(b.mask.sum(0)[b.mask.any(0)].mean()) / S)
        yy, xx = np.nonzero(b.mask)
        q = np.polyfit(xx / S, yy / S, 2) if b.width > 3 * S else None
        if q is not None:
            M["balken_kruemmung"].append(abs(q[0]) * (b.width / S) ** 2 / 4)     # Pfeilhöhe
        # Abweichung der Balkenrichtung von der Richtung der Köpfe
        # Abstände in der Gruppe: nur verschiedene x (keine Akkorde), mindestens vier Noten, gleichmäßig gebalkt
        x = np.array(sorted({round(h.left + h.width / 2) for h in hs}), float)
        x = x[np.r_[True, np.diff(x) > .6 * S]]
        if len(x) >= 4 and len({tuple(sorted(len(nach(h, "beam")) for h in [g_])) for g_ in hs}) == 1:
            d = np.diff(x)
            M["abstand_streuung"].append(float(d.std() / d.mean()))
    for b in (o for o in O if o.clsname == "thin_barline"):
        if b.height > 2.5 * S:
            M["taktstrich_neigung"].append(neigung(b)[0])
            if b.height < 7 * S:
                M["taktstrich_laenge"].append(b.height / S)
    return {k: [float(v) for v in x] for k, x in M.items()}


def echt():
    from smashcima.assets.AssetRepository import AssetRepository
    from smashcima.assets.datasets.MuscimaPP import MuscimaPP
    d = AssetRepository.default().resolve_bundle(MuscimaPP).cropobjects_directory      # lädt MUSCIMA++ beim ersten Mal
    je = defaultdict(lambda: defaultdict(list))
    with mp.Pool(6) as p:
        for w, m in p.imap_unordered(seite, sorted(d.glob("*.xml"))):
            for k, v in m.items():
                je[w][k] += v
    OUT.mkdir(exist_ok=True)
    (OUT / "varianz_echt.json").write_text(json.dumps(je))


def unser_eines(a):
    """Zeichnet ein System und protokolliert, wo der Prototyp seine Striche und Köpfe hinsetzt."""
    import gt_2_rendern as R
    import verovio_handwriting as V
    k, seed = a
    rng = random.Random(seed)
    svg = R.satz(k, rng, seed)
    if svg is None:
        return None
    P = defaultdict(list)
    og, ol, os_ = V.Pen.glyph, V.Pen.line, V.Pen.stroke

    def glyph(self, label, x, y, scale=1.0, side=0, max_w=None):
        if label.startswith("smufl::notehead"):
            P["kopf"].append((x, y, scale, side))
        return og(self, label, x, y, scale, side, max_w)

    def line(self, label, p, q, scale=1.0):
        P[label].append((tuple(map(float, p)), tuple(map(float, q))))
        return ol(self, label, p, q, scale)

    def stroke(self, pts, width, taper=False):
        if len(pts) == 12 and width in (3.2, 8):
            P["takt"].append((tuple(map(float, pts[0])), tuple(map(float, pts[-1]))))
        return os_(self, pts, width, taper)
    V.Pen.glyph, V.Pen.line, V.Pen.stroke = glyph, line, stroke
    try:
        w, m = rng.choice(R.G["schreiber"]), rng.uniform(.8, 1.6)
        _, heads, *_ = V.render_page(svg, R.G["repo"], w, lambda b, h: np.full((h, b, 3), 230, np.uint8), rng, R.G["bboxes"], k["system"], m)
    except Exception:  # noqa: BLE001
        return None
    finally:
        V.Pen.glyph, V.Pen.line, V.Pen.stroke = og, ol, os_
    S, M = V.PX_SP, defaultdict(list)
    M["kopf_lage"] = [h[2] for h in heads]
    for (x0, y0), (x1, y1) in P["smufl::stem"]:
        if abs(y1 - y0) > 1.5 * S:
            M["hals_neigung"].append(math.degrees(math.atan((x1 - x0) / (y0 - y1))))
    for (x0, y0), (x1, y1) in P["takt"]:
        M["taktstrich_neigung"].append(math.degrees(math.atan((x1 - x0) / (y0 - y1))))
        if abs(y1 - y0) < 7 * S:
            M["taktstrich_laenge"].append(abs(y1 - y0) / S)
    stems = P["smufl::stem"]
    for (x0, y0), (x1, y1) in P["smashcima::beam"]:
        xs = sorted(s[0][0] for s in stems if x0 - 5 <= s[1][0] <= x1 + 5 and min(y0, y1) - 2 * S < s[1][1] < max(y0, y1) + 2 * S)
        if len(xs) >= 4:
            d = np.diff([x for j, x in enumerate(xs) if j == 0 or x - xs[j - 1] > .6 * S])
            if len(d) >= 3:
                M["abstand_streuung"].append(float(d.std() / d.mean()))
    return w, dict(M)


def unser(d, n):
    import gt_2_rendern as R
    K = json.loads((Path(d) / "kandidaten.json").read_text())
    random.Random(1).shuffle(K)
    R.start(Path(d), "x")
    je = defaultdict(lambda: defaultdict(list))
    with mp.Pool(5) as p:
        for r in p.imap_unordered(unser_eines, [(k, i + 1) for i, k in enumerate(K[:n])]):
            if r:
                for k, v in r[1].items():
                    je[r[0]][k] += v
    (OUT / "varianz_unser.json").write_text(json.dumps(je))


def vergleich():
    E, U = (json.loads((OUT / f"varianz_{n}.json").read_text()) for n in ("echt", "unser"))
    print(f"{'':22s} {'echt: Median':>12s} {'5 %':>7s} {'95 %':>7s} {'Streuung je Schreiber':>22s} {'Schreiber untereinander':>24s} | {'unser: Median':>13s} {'5 %':>7s} {'95 %':>7s} {'Streuung':>9s}")
    for k in sorted({k for w in E.values() for k in w}):
        alle = np.concatenate([w[k] for w in E.values() if len(w.get(k, [])) >= 8] or [[np.nan]])
        innen = np.median([np.subtract(*np.percentile(w[k], [84, 16])) / 2 for w in E.values() if len(w.get(k, [])) >= 8] or [np.nan])
        zw = np.std([np.median(w[k]) for w in E.values() if len(w.get(k, [])) >= 8] or [np.nan])
        z = f"{k:22s} {np.median(alle):12.2f} {np.percentile(alle, 5):7.2f} {np.percentile(alle, 95):7.2f} {innen:22.2f} {zw:24.2f} |"
        u = [w[k] for w in U.values() if w.get(k)]
        if u:
            u = np.concatenate(u)
            z += f" {np.median(u):13.2f} {np.percentile(u, 5):7.2f} {np.percentile(u, 95):7.2f} {np.subtract(*np.percentile(u, [84, 16])) / 2:9.2f}"
        print(z)


if __name__ == "__main__":
    {"echt": echt, "unser": lambda: unser(sys.argv[2], int((sys.argv[3:] or [150])[0])), "vergleich": vergleich}[sys.argv[1]]()
