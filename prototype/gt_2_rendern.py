"""Schritt 2: Systeme handschriftlich rendern, gegen das LMX-Ziel zählen, Liste im Format von lighton_musicorpus schreiben.

    .venv/bin/python prototype/gt_2_rendern.py DIR --je-korpus 2500 [--wurzel hand_syn] [--prozesse 14]
DIR enthält kandidaten.json und xml/ aus Schritt 1; es entstehen bilder/, liste.jsonl und bericht.json.
Nur Systeme, deren gezeichnete Zeichen zum Ziel passen, kommen in die Liste. Gleiche Eingabe und Seed -> gleiche Bilder.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import random
import resource
import signal
import time
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing.connection import wait
from pathlib import Path

import cv2
import verovio
import verovio_handwriting as V
import worte as WO
from zeichensatz_omniomr import Zeichensatz

# nicht Teil des Ziels (reines Notenlesen), darf im Bild fehlen
OHNE_BELANG = {"label", "labelAbbr", "mNum", "grpSym", "dynam", "dir", "tempo", "verse", "syl", "breath", "pedal", "fing",
               "harm", "reh", "voltaBracket", "systemDivider"}
PAPIER_OHNE = (9, 10)   # fremde Noten scheinen durch, in Blöcke zerschnitten
HISTORISCH = .6         # Anteil der Bilder mit einer historischen Hand
ZEIT = 600               # s je System; nach der Uhr gemessen, deshalb großzügig, falls der Rechner ausgelastet ist
G = {}


def pruefe(soll, ist, skipped):
    s = Counter(soll)
    g = [f"nicht gezeichnet {k}" for k in skipped if k.split(":")[0] not in OHNE_BELANG]
    if ist["noten"] + ist["pausen"] != s["noten"] + s["pausen"] - s["print-object:no"]:
        g.append("Noten/Pausen")
    if ist["vorzeichen"] != s["vorzeichen"]:
        g.append("Vorzeichen")
    for ziel, klasse in (("slur", "slur"), ("tied", "tie")):
        if ist[klasse] < max(s[ziel + ":start"], s[ziel + ":stop"]):
            g.append("Bögen " + klasse)
    for k in ("staccato", "accent", "strong-accent", "tenuto", "staccatissimo", "fermata"):
        if ist[k] < s[k]:
            g.append("Artikulation " + k)
    if ist["schraegstrich"] != s["grace:slash"]:
        g.append("Schrägstrich")
    if (ist["tremolo"] > 0) != any(k.startswith("tremolo") and k not in ("tremolo:start", "tremolo:stop") and s[k] for k in s) \
            and not (s["tremolo:start"] or s["tremolo:stop"]):
        g.append("Tremolo")
    if ist["arpeggio"] != s["arpeggio_akkorde"]:
        g.append("Arpeggio")
    if ist["triller"] != s["trill-mark"]:
        g.append("Triller")
    return g


def kopf_im_bild(svg, system):
    """Je Notenzeile des Systems: [Quinten, Schlüsselzeichen, Taktart gezeichnet] im ersten Takt, vor den Noten."""
    cls = lambda g, c: c in (g.get("class") or "").split()  # noqa: E731
    sy = [g for g in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}g") if cls(g, "system")][system]
    takt = next(g for g in sy.iter("{http://www.w3.org/2000/svg}g") if cls(g, "measure"))
    out = []
    for st in [g for g in takt if cls(g, "staff")]:
        codes = {c: [u.get("{http://www.w3.org/1999/xlink}href")[1:5] for g in st if cls(g, c) for u in g.iter("{http://www.w3.org/2000/svg}use")]
                 for c in ("clef", "keySig", "meterSig")}
        q = codes["keySig"].count("E262") - codes["keySig"].count("E260")
        s = {"E050": "G", "E052": "G", "E053": "G", "E062": "F", "E05C": "C"}.get((codes["clef"] or [""])[0])
        out.append([q, s, bool(codes["meterSig"])])
    return out


def kopf_gleich(soll, ist):
    """Schlagzeugschlüssel und Zeilen ohne Schlüsselangabe werden nur auf Tonart und Taktart verglichen."""
    return len(soll) == len(ist) and all(
        a[0] == b[0] and a[2] == b[2] and (a[1] not in ("G", "F", "C") or a[1] == b[1]) for a, b in zip(soll, ist))


def start(dir_, wurzel, praefix="hand"):
    signal.signal(signal.SIGALRM, zeitgrenze)
    assets = V.AssetRepository.default()
    G.update(dir=dir_, wurzel=wurzel, praefix=praefix, assets=assets, bboxes=V.load_bboxes(),
             repo=Zeichensatz(assets.resolve_bundle(V.MuscimaPPGlyphs).load_symbol_repository()))
    G["schreiber"] = [f"mpp:{w}" for w in sorted(G["repo"].mpp.get_all_styles())]
    G["buecher"] = [f"omni:{b}" for b in G["repo"].buecher]
    verovio.enableLog(verovio.LOG_OFF)
    cv2.setNumThreads(1)


def satz(k, rng, seed, condense="none"):
    xml, _ = V.filter_musicxml(G["dir"] / "xml" / f"{k['name']}.musicxml", G.get("worte") and WO.teile)
    tk = verovio.toolkit()
    tk.setOptions({"xmlIdSeed": seed % 2**30 + 1, "breaks": "encoded", "condense": condense, "svgViewBox": True, "header": "none", "footer": "none",
                   "pageMarginLeft": 60, "pageMarginRight": 40, "pageHeight": 60000, "adjustPageHeight": True,
                   "pageWidth": int(k["breite_raeume"] * 18 * rng.uniform(.95, 1.12)) + 100, "minLastJustification": 0.0})
    return tk.renderToSVG(1) if tk.loadData(xml) and tk.getPageCount() == 1 else None


def zeitgrenze(*_):
    raise TimeoutError(f"über {ZEIT} s")


def eines(k):
    """-> {name, g: Ausschlussgründe, z: Eintrag oder None}. Ein schon vorhandenes Bild (früherer Lauf) wird nicht neu gezeichnet:
    Schreiber und Unordnung folgen aus dem Seed, geprüft wird dann nur noch der Kopf."""
    z, d = k["eintrag"], G["dir"]
    rel = f"bilder/{k['name']}.jpg"
    seed = int(hashlib.sha256(z["id"].encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)
    img = cv2.imread(str(d / rel)) if (d / rel).exists() and (d / rel).read_bytes()[-2:] == b"\xff\xd9" else None
    signal.alarm(ZEIT)
    try:
        svg = satz(k, rng, seed, "auto" if img is not None else "none")
        if svg is None:
            return {"name": k["name"], "g": ["Verovio lädt nicht"], "z": None}
        if not kopf_gleich(k["kopf"], kopf_im_bild(svg, k["system"])):
            return {"name": k["name"], "g": ["Kopf (Schlüssel, Tonart, Taktart)"], "z": None}
        dom = V.MzkPaperStyleDomain(G["assets"], rng)
        dom.current_patch = dom.all_patches[rng.choice([j for j in range(len(dom.all_patches)) if j not in PAPIER_OHNE])]
        if "vorgabe" in G:              # eine bestimmte Hand mit eigenem Papier und Stil, siehe bruckner_4_pool.py
            schreiber, m, papier, stil = G["vorgabe"](dom, rng)
        else:
            schreiber, m = rng.choice(G["buecher"] if rng.random() < HISTORISCH else G["schreiber"]), rng.uniform(.8, 1.7)
            papier, stil = V.paper_maker(G["assets"], dom, rng), None
        if G.get("worte"):
            hand = "bruckner" if "bruckner" in schreiber else schreiber if schreiber.startswith("omni") else f"mpp:{int(schreiber[4:]):02d}"
            haken = WO.haken(hand, rng, V.nums, V.SP)
            stil = (stil or {}) | {"text": haken}
        if img is None:
            img, _, skipped, _, ist = V.render_page(svg, G["repo"], schreiber, papier, rng, G["bboxes"], k["system"], m, stil)
            g = pruefe(k["soll"], ist, skipped)
            if g:
                return {"name": k["name"], "g": g, "z": None}
            cv2.imwrite(str(d / rel), img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(82, 93)])
    except Exception as e:  # noqa: BLE001
        return {"name": k["name"], "g": [f"Ausnahme {type(e).__name__}: {str(e)[:40]}"], "z": None}
    finally:
        signal.alarm(0)
    neu = {a: b for a, b in z.items() if a not in ("ziel_voll", "tokens_voll", "voll_grund", "bild_aug", "aug_stufe", "bild_render", "ausserhalb")}
    neu |= {"id": G["praefix"] + "/" + z["id"], "quelle_id": z["id"], "bild": rel, "wurzel": G["wurzel"], "bild_groesse": [img.shape[1], img.shape[0]],
            "voll_erlaubt": False, "schrift": schreiber, "satz": {"unordnung": round(m, 2), "px_pro_raum": V.PX_SP}}
    return {"name": k["name"], "g": [], "z": neu}


def kind(k, rohr):
    resource.setrlimit(resource.RLIMIT_AS, (12 * 2**30, 12 * 2**30))     # lieber ein Ausschluss als ein volles System
    rohr.send(eines(k))


def einzeln(offen, n):
    """Jedes System in einem eigenen, abgezweigten Prozess: Verovio kann abstürzen (C++), das darf nur dieses System kosten."""
    offen, laeuft = iter(offen), {}
    while True:
        while len(laeuft) < n and (k := next(offen, None)) is not None:
            ende, rohr = mp.Pipe(duplex=False)
            p = mp.Process(target=kind, args=(k, rohr))
            p.start()
            rohr.close()
            laeuft[ende] = (p, k["name"], time.monotonic())
        if not laeuft:
            return
        for ende in wait(list(laeuft), timeout=5):
            p, name, _ = laeuft.pop(ende)
            try:
                r = ende.recv()
            except EOFError:
                p.join()
                r = {"name": name, "g": [f"Absturz (Exit {p.exitcode})"], "z": None}
            p.join()
            yield r
        for ende, (p, name, t) in list(laeuft.items()):
            if time.monotonic() - t > ZEIT + 60:
                del laeuft[ende]
                p.kill()
                p.join()
                yield {"name": name, "g": ["Absturz (über der Zeitgrenze)"], "z": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--je-korpus", type=int, default=25)
    ap.add_argument("--wurzel", default="hand_syn")
    ap.add_argument("--praefix", default="hand", help="Anfang der id, je Fassung verschieden")
    ap.add_argument("--prozesse", type=int, default=14)
    ap.add_argument("--worte", action="store_true", help="Dynamik und Vortragsworte mitzeichnen (nicht Teil des Ziels)")
    ap.add_argument("--je-klasse", help="statt --je-korpus, wie in Schritt 1")
    a = ap.parse_args()
    (a.dir / "bilder").mkdir(exist_ok=True)
    K = json.loads((a.dir / "kandidaten.json").read_text())
    akte = a.dir / "ergebnis.jsonl"      # wächst mit; ein neuer Aufruf macht dort weiter
    R = {r["name"]: r for r in map(json.loads, akte.read_text().splitlines())} if akte.exists() else {}
    offen = [k for k in K if k["name"] not in R]
    print(len(offen), "offen", flush=True)
    start(a.dir, a.wurzel, a.praefix)
    G["worte"] = a.worte
    if a.worte:
        WO.laden()
    for i, r in enumerate(einzeln(offen, a.prozesse), 1):
        R[r["name"]] = r
        with open(akte, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if i % 500 == 0:
            print(i, "von", len(offen), flush=True)
    assert all(k["name"] in R for k in K), "nicht alle Kandidaten bearbeitet"
    klassen = dict(x.split("=") for x in a.je_klasse.split(",")) if a.je_klasse else None
    n, gruende, gut = Counter(), Counter(), []
    for k in K:
        r = R[k["name"]]
        gruende.update(r["g"])
        if r["z"]:
            topf = r["z"]["zeilenklasse"] if klassen else r["z"]["korpus"]
            if n[topf] < (int(klassen[topf]) if klassen else a.je_korpus):
                n[topf] += 1
                gut.append(r["z"])
    (a.dir / "liste.jsonl").write_text("".join(json.dumps(z, ensure_ascii=False) + "\n" for z in gut), encoding="utf-8")
    (a.dir / "bericht.json").write_text(json.dumps({"kandidaten": len(K), "bestanden": sum(bool(r["z"]) for r in R.values()), "in_liste": n,
                                                    "ausschlussgruende": gruende.most_common()}, ensure_ascii=False, indent=1))
    print("fertig", dict(n), "| bestanden", sum(bool(r["z"]) for r in R.values()), "von", len(K), gruende.most_common(25))


if __name__ == "__main__":
    main()
