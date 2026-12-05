"""Bruckner-Hand, Schritt 4: ganzer Pool in seiner Schrift. Aufruf und Ausgabe wie gt_2_rendern.py, fortsetzbar.

    .venv/bin/python prototype/bruckner_4_pool.py DIR --je-korpus 99999 --wurzel hand_syn_capella_bruckner --praefix hand_bruckner
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gt_2_rendern as R  # noqa: E402
import bruckner_3_rendern as B  # noqa: E402

start = R.start


def start_bruckner(*a):
    start(*a)
    h, hell = B.einrichten("awnmushs19478")

    def vorgabe(dom, rng):
        dom.current_patch = dom.all_patches[rng.choice(hell)]
        m, heller = rng.uniform(.8, 1.25), rng.uniform(-6, 14)
        stil = B.STIL | {"tinte": tuple(v + heller for v in B.STIL["tinte"]), "taktstrich": rng.uniform(2.4, 3.2), "kraft": rng.uniform(.5, .75)}
        if R.G.get("worte"):
            stil["zeichen"] = R.WO.laden()["zeichen"]
        return h, m, B.papier(dom, rng), stil
    R.G["vorgabe"] = vorgabe


if __name__ == "__main__":
    R.start = start_bruckner
    R.main()
