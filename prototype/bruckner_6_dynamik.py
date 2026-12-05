"""Bruckner-Hand, Schritt 6: Dynamik aus WAB 106. Der Detektor kennt sie nicht, deshalb: Tinte außerhalb seiner Kästen, als Wörter zusammengefasst.

    .venv/bin/python prototype/bruckner_6_dynamik.py suchen     -> out/bruckner/dynamik_kandidaten.pkl
Ausgewählt wird am Blatt von Hand, das Ergebnis liest worte.py.
"""
import csv
from functools import partial
import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import bruckner_2_ausschneiden as A  # noqa: E402

S, QUELLE = A.S, "awnmushs19478"


def band(a, ab=.45):
    bild, d, r = a
    cv2.setNumThreads(1)
    b = A.Band(bild, d, r)
    if b.tinte < 10:
        return []
    frei = b.B.copy()
    for z in b.Z:                                                # erklärte Zeichen ausblenden, knapp
        if z[0] not in ("tie", "slur", "repeat1Bar") and z[1] > ab:
            x0, y0, x1, y1 = (int(max(v, 0)) for v in z[2:])
            frei[y0:y1 + 1, x0:x1 + 1] = False
    n, lab, st, _ = cv2.connectedComponentsWithStats(frei.astype(np.uint8), connectivity=8)
    gut = np.zeros(n, bool)
    for i in range(1, n):
        w, h, f = st[i, 2] / S, st[i, 3] / S, st[i, 4]
        gut[i] = f > .08 * S * S and h < 4.5 and w < 5 and not (w > 2.5 and h < .6) and not (h > 2 and w < .35)
    m = gut[lab].astype(np.uint8)
    wort = cv2.dilate(m, np.ones((int(.25 * S), int(.6 * S)), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wort, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        t = (lab[y:y + h, x:x + w] == i) & (m[y:y + h, x:x + w] > 0)
        yy, xx = np.where(t)
        if not len(yy):
            continue
        x0, x1, y0, y1 = x + xx.min(), x + xx.max() + 1, y + yy.min(), y + yy.max() + 1
        w, h = (x1 - x0) / S, (y1 - y0) / S
        if not (.9 < h < 5 and .6 < w < 12) or t.sum() < .35 * S * S or x0 < 2 or y0 < 2 or x1 > b.W - 2 or y1 > b.H - 2:
            continue
        maske = cv2.dilate(t[yy.min():yy.max() + 1, xx.min():xx.max() + 1].astype(np.uint8), np.ones((3, 3), np.uint8))
        al = (b.T[y0:y1, x0:x1] * maske * 255).astype(np.uint8)
        out.append(dict(al=cv2.imencode(".png", al)[1], w=w, h=h, band=Path(bild).name, x=int(x0), y=int(y0)))
    return out


def merkmal(al):
    """Form in einem Feld von 24 x 24, dazu Größe; für die Ähnlichkeit."""
    h, w = al.shape
    f = 22 / max(h, w)
    k = cv2.resize(al, (max(int(w * f), 1), max(int(h * f), 1)), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = np.zeros((24, 24), np.float32)
    y, x = (24 - k.shape[0]) // 2, (24 - k.shape[1]) // 2
    g[y:y + k.shape[0], x:x + k.shape[1]] = k
    g = cv2.GaussianBlur(g, (0, 0), 1.2).ravel()
    return np.r_[g / (np.linalg.norm(g) + 1e-6), .25 * np.log(h / S), .25 * np.log(w / S)]


def main():
    meta = {r["band_path"] for r in csv.DictReader(open(A.GAN / "bands.csv")) if r["source_id"] == QUELLE}
    J = []
    for z in open(A.LAUF / "infer_dev.jsonl"):
        if f'"{QUELLE}"' in z[:1200]:
            r = json.loads(z)
            i = r["input"]
            assert i["band_path"] in meta or Path(i["band_path"]).name in meta
            J.append((A.GAN / "images" / i["band_path"], float(i["d_orig"]), r))
    with mp.Pool(4) as p:
        K = [k for v in p.imap(band, J) for k in v]
        K2 = [k for v in p.imap(partial(band, ab=.8), J) for k in v]
    for k in K + K2:
        k["m"] = merkmal(cv2.imdecode(k["al"], 0))
    (A.OUT / "dynamik_kandidaten.pkl").write_bytes(pickle.dumps(K + K2))          # Nummern der ersten Suche bleiben
    print(len(J), "Bänder", len(K), "Kandidaten")


if __name__ == "__main__":
    main()
