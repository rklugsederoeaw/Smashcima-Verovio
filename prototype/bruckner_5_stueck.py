"""Bruckner-Hand, Schritt 5: ein ganzes Stück (MusicXML) als Seite in seiner Notenschrift, mit Worten und Dynamik.

    .venv/bin/python prototype/bruckner_5_stueck.py IN.musicxml AUS.png [--seed 1] [--breite 2500] [--titel "Graduale"]
Die Worte kommen aus einer Computer-Schreibschrift, nicht von Bruckner. Nur zum Ansehen, keine Trainingsdaten.
"""
import argparse
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import verovio  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import bruckner_3_rendern as B  # noqa: E402
import gt_2_rendern as R  # noqa: E402
from pfade import pfad  # noqa: E402
import verovio_handwriting as V  # noqa: E402

SCHRIFT = str(pfad("SCHRIFTEN") / "VLADIMIR.TTF")
SCHRIFT_J = str(pfad("SCHRIFTEN") / "RAGE.TTF")       # für J und Dynamik, in der anderen Schrift wie G und bb zu lesen
DYNAMIK = {"E520": "p", "E521": "m", "E522": "f", "E52A": "ppp", "E52B": "pp", "E52C": "mp", "E52D": "mf", "E52F": "ff", "E530": "fff",
           "E539": "sfz", "E534": "fp"}


def schreibe(ink, text, x, y, px, rng, dick=0, schrift=SCHRIFT):
    """Wort mit Grundlinie y in die Tintenschicht, jedes Mal ein wenig anders."""
    f = ImageFont.truetype(schrift, round(px * rng.uniform(.95, 1.06)))
    w, h = int(f.getlength(text) + 2 * px), int(3 * px)
    im = Image.new("L", (w, h))
    d, vor = ImageDraw.Draw(im), 0
    if text[0] == "J":                                           # das J dieser Schrift liest sich wie ein G
        g = ImageFont.truetype(SCHRIFT_J, round(.95 * f.size))
        d.text((px, 1.8 * px), "J", 255, g, anchor="ls")
        vor, text = g.getlength("J") * .9, text[1:]
    d.text((px + vor, 1.8 * px), text, 255, f, anchor="ls", stroke_width=dick)
    a = np.array(im, np.float32) / 255
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    p = [rng.uniform(0, 6.3) for _ in range(4)]
    a = cv2.remap(a, xx + 1.4 * np.sin(yy / 13 + p[0]) + 1.2 * np.sin(xx / 31 + p[1]), yy + 1.6 * np.sin(xx / 23 + p[2]) + .8 * np.sin(xx / 9 + p[3]), cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((px, 1.8 * px), rng.gauss(.8, .9), 1)
    a = cv2.warpAffine(a, M, (w, h))
    x0, y0 = round(x - px), round(y - 1.8 * px + rng.gauss(0, 1.5))
    u, o = max(-x0, 0), max(-y0, 0)
    ziel = ink[max(y0, 0):max(y0 + h, 0), max(x0, 0):max(x0 + w, 0)]
    np.maximum(ziel, a[o:o + ziel.shape[0], u:u + ziel.shape[1]], out=ziel)


def ohne_doppelte_schluessel(root):
    """Capella wiederholt am Zeilenende den geltenden Schlüssel; im Notentext steht dort nichts."""
    weg = 0
    for part in root.findall("part"):
        gilt = {}
        for at in part.iter("attributes"):
            for c in at.findall("clef"):
                wert = tuple(c.findtext(k) for k in ("sign", "line", "clef-octave-change"))
                if gilt.get(c.get("number")) == wert:
                    at.remove(c)
                    weg += 1
                gilt[c.get("number")] = wert
    return weg


def text_haken(rng, offen, silben):
    dyn = []                                                     # Dynamikzeichen, hinter denen Worte beginnen müssen

    eigene = R.WO.haken("bruckner", rng, V.nums, V.SP)          # Dynamik und Vortragsworte, soweit möglich in Bruckners Hand

    class Haken:
        hindernis = property(lambda s: eigene.hindernis, lambda s, h: setattr(eigene, "hindernis", h))

        def __call__(s, pen, warp, tag, c, el, ox, oy):
            return eigene(pen, warp, tag, c, el, ox, oy) if c in ("dynam", "dir", "tempo") else f(pen, warp, tag, c, el, ox, oy)

    def f(pen, warp, tag, c, el, ox, oy):
        if c == "grpSym" or c == "mNum":                         # Klammer und Taktzahlen stehen nicht in der Handschrift
            return True
        if tag == "use" and c == "dynam":
            x, y = V.nums(el.get("transform"))[:2]
            code = (el.get("{http://www.w3.org/1999/xlink}href") or el.get("href"))[1:5]
            dyn.append((x + ox, y + oy, len(DYNAMIK.get(code, "p"))))
            if code in DYNAMIK:
                schreibe(pen.ink, DYNAMIK[code], *warp(x + ox, y + oy), 2.9 * V.PX_SP, rng, 0, SCHRIFT_J)
            else:
                offen.append(code)
            return True
        if tag == "text":
            t = " ".join("".join(el.itertext()).split())
            if t:
                silben.extend([t] * (c == "syl"))
                x, y = float(el.get("x")) + ox, float(el.get("y")) + oy
                x += max([(1 + 1.2 * n) * V.SP for a, b, n in dyn if abs(a - x) < 1.5 * V.SP and abs(b - y) < 1.2 * V.SP], default=0)
                px, py = warp(x, y)
                gr = (3.1 if c == "label" else 2.5) * V.PX_SP
                if el.get("text-anchor") in ("end", "middle"):
                    px -= ImageFont.truetype(SCHRIFT, round(gr)).getlength(t) / (1 if el.get("text-anchor") == "end" else 2)
                schreibe(pen.ink, t, px, py, gr, rng)
            return True
        if tag == "rect" and c == "syl":
            x, y, w = (float(el.get(k)) for k in ("x", "y", "width"))
            pen.stroke([warp(x + ox, y + oy), warp(x + w + ox, y + oy - 15)], 2.6)
            return True
        return False
    return Haken()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("aus", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--breite", type=int, default=2500)
    ap.add_argument("--titel", default="")
    ap.add_argument("--stimmen", help="Namen vor dem ersten System, durch Komma getrennt")
    ap.add_argument("--verhaeltnis", type=float, default=0, help="Breite durch Höhe der Seite, 1.414 für A4 quer; unten wird Papier ergänzt")
    a = ap.parse_args()
    R.start(None, "-")
    import worte_bauen as WB                                     # Worte dieses Stücks, die im Wortschatz der Pools fehlen
    neu = sorted(WB.worte_der_datei(a.src))
    for s in WB.SCHRIFTEN["alt"]:
        R.WO.laden()["ersatz"][s].update(WB.ersatz((s, neu))[1])
    h, hell = B.einrichten("awnmushs19478")
    rng = random.Random(a.seed)
    tk = verovio.toolkit()
    tk.setOptions({"xmlIdSeed": 1, "breaks": "encoded", "svgViewBox": True, "header": "none", "footer": "none", "adjustPageHeight": True, "pageHeight": 60000,
                   "pageWidth": a.breite, "pageMarginLeft": 130, "pageMarginRight": 80, "pageMarginTop": 60, "lyricTopMinMargin": 3.0,
                   "minLastJustification": 0.0, "rightMarginBarLine": 1.5, "rightMarginMeterSig": 3.0, "leftMarginAccid": 1.6})
    x = ET.parse(a.src).getroot()
    print("wiederholte Schlüssel entfernt:", ohne_doppelte_schluessel(x))
    if a.stimmen:
        namen, teile = a.stimmen.split(","), x.findall("part-list/score-part")
        assert len(namen) == len(teile), f"{len(teile)} Stimmen in der Datei"
        for n_, sp in zip(namen, teile):
            sp.find("part-name").text = n_
            for i in sp.findall("score-instrument"):             # sonst nimmt Verovio den Namen des Midi-Klangs
                sp.remove(i)
    assert tk.loadData(ET.tostring(x, encoding="unicode")) and tk.getPageCount() == 1
    svg = tk.renderToSVG(1)
    a.aus.with_suffix(".svg").write_text(svg, encoding="utf-8")
    n = sum("system" in (g.get("class") or "").split() for g in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}g"))
    W, H = (int(v * 10 * V.K) for v in V.nums(svg.split('viewBox="')[1].split('"')[0])[2:])
    kopf = int(9 * V.PX_SP)
    H, W = H + kopf + 120, W + 60
    if a.verhaeltnis:
        assert H <= W / a.verhaeltnis, f"zu hoch, --breite mindestens {a.breite * H * a.verhaeltnis / W:.0f}"
        H = round(W / a.verhaeltnis)
    dom = V.MzkPaperStyleDomain(R.G["assets"], rng)
    dom.current_patch = dom.all_patches[rng.choice(hell)]
    seite = cv2.resize(B.papier(dom, rng)(W, H), (W, H)).astype(np.float32)
    offen, silben, summe = [], [], {}
    for s in range(n):
        ys = [V.nums(el.get("d"))[1] + oy for tag, cls, _, el, _, oy in V.walk(svg, s) if tag == "path" and cls and cls[-1] == "staff"]
        oben, lagen = round((min(ys) - 14 * V.SP) * V.K) + kopf, []
        _, _, skipped, fremd, ist = V.render_page(svg, R.G["repo"], h, lambda w, h_: np.full((h_, w, 3), 255, np.uint8), rng, R.G["bboxes"], s, .9,
                                                  B.STIL | {"text": text_haken(rng, offen, silben), "schichten": lagen.extend, "zeichen": R.WO.laden()["zeichen"]})
        assert lagen
        for al, farbe in lagen:
            u, rand = max(-oben, 0), al[:, W:].max(initial=0)
            assert rand < .05, "Musik läuft über den rechten Rand"
            ziel = seite[max(oben, 0):oben + al.shape[0], :al.shape[1]]
            al = np.clip(al[u:u + ziel.shape[0], :ziel.shape[1]], 0, 1)[..., None]
            ziel[:] = ziel * (1 - al) + farbe * al
        for k, v in ist.items():
            summe[k] = summe.get(k, 0) + v
        print("System", s + 1, "nicht gezeichnet:", dict(skipped), "fremd:", dict(fremd))
    if a.titel:
        ink = np.zeros((H, W), np.float32)
        schreibe(ink, a.titel, W * .5 - 4.5 * V.PX_SP * len(a.titel) * .22, kopf * .62, 5 * V.PX_SP, rng, 1)
        al = cv2.GaussianBlur(ink ** B.STIL["kraft"], (0, 0), .8)[..., None] * .9
        seite = seite * (1 - al) + np.array(B.STIL["tinte"]) * al
    seite += np.random.default_rng(a.seed).normal(0, 2.2, (H, W, 1))
    cv2.imwrite(str(a.aus), np.clip(seite, 0, 255).astype(np.uint8))
    soll = {"noten": len(x.findall(".//note/pitch")), "pausen": len(x.findall(".//note/rest")), "vorzeichen": len(x.findall(".//note/accidental")),
            "tie": len(x.findall(".//tied[@type='start']")), "slur": len(x.findall(".//slur[@type='start']")), "punkte": len(x.findall(".//note/dot")),
            "silben": len(x.findall(".//lyric"))}
    print(W, H, "\nSoll", soll, "\nIst ", summe | {"silben": len(silben)}, "\nDynamik ohne Form:", offen)


if __name__ == "__main__":
    main()
