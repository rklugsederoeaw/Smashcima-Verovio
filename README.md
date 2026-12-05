# Smashcima-Verovio

This is a fork of [Smashcima](https://github.com/OMR-Research/Smashcima). It adds two bug fixes and an experimental renderer in which Verovio does the engraving and the result is drawn with cut-outs of real handwriting.

![One system of a song with piano accompaniment, drawn by the prototype in a historical hand on synthetic paper](docs/assets/openscore_lc4945807_p01_s01.jpg)

*Example output: one system from the OpenScore Lieder Corpus, engraved by Verovio and drawn in a historical hand. The symbols are cut-outs from handwritten pages of UFAL.OmniOMR; this image is therefore licensed under CC BY-NC-SA 4.0, not under Apache 2.0.*

## Main project and thanks

Smashcima synthesizes images of handwritten music as training data for optical music recognition (OMR). What the project does, how to install it and how it is built is described in the main project:

**https://github.com/OMR-Research/Smashcima**

This repository repeats none of that. It contains the state of the main project (`main` after v1.1.2) plus only what is described below.

We thank Jiří Mayer, Jan Hajič jr. and the Prague Music Computing Group for making Smashcima openly available. The glyph repositories and the paper synthesis that our work builds on come from Smashcima.

## Fixed bugs

Both fixes are in the `smashcima/` package, have tests, and have been offered to the main project as pull requests.

| Bug | Cause | Fix | Upstream |
|---|---|---|---|
| Glyph extraction crashes with OpenCV 5, already when the `MuscimaPPGlyphs` bundle is installed for the first time. | `cv2.findNonZero` returns an array of shape `(N, 2)` in OpenCV 5 and `(N, 1, 2)` in OpenCV 4. | `reshape(-1, 2)` in `get_line_endpoints.py`, which handles both. | [PR #6](https://github.com/OMR-Research/Smashcima/pull/6) |
| The seam between paper blocks is computed on wrong values. | The seam cost subtracts `uint8` arrays, so a difference of −1 wraps around to 255. | Cast to floating point before subtracting (`Quilter.py`). | [PR #7](https://github.com/OMR-Research/Smashcima/pull/7) |
| The paper background is not reproducible even with a fixed seed. | `random_patch` uses the global `np.random` instead of the `rng` given to the `Quilter`. | Pass the `rng` through. | [PR #7](https://github.com/OMR-Research/Smashcima/pull/7) |
| Some paper textures show clearly visible tiles. | Blocks cut from bright and dark places of the source patch end up next to each other. | Subtract slow brightness changes before quilting; grain and small stains are kept (`flatten_brightness`). | [PR #7](https://github.com/OMR-Research/Smashcima/pull/7) |

The tests are in `tests/assets/GetLineEndpointsTest.py` and `tests/synthesis/QuilterTest.py`. Because of the changes to the paper, backgrounds look different here than in the main project, and the same seed gives a different background.

Reported, but not fixed here:

- [Issue #8](https://github.com/OMR-Research/Smashcima/issues/8): `MusicXmlLoader` fails on double accidentals and on measure rests in a second voice.
- [Issue #9](https://github.com/OMR-Research/Smashcima/issues/9): overfull systems run past the end of the staff, scores with more staves than the page fail, the package needs Python 3.10 instead of 3.8, and the test runs exit with code 0 even when tests fail.

The prototype bypasses the loader and the layout instead of fixing them.

## Our addition: Verovio engraves, handwriting draws

In `prototype/`, [Verovio](https://www.verovio.org) takes the role of the engraver. It decides where every symbol goes; the drawing is done with cut-outs of real handwriting. From Smashcima, the prototype keeps the glyph repositories (MUSCIMA++) and the paper synthesis. The loader, the scene model and the column layout are not used. This also makes it possible to draw scores that the loader cannot read.

How it works:

1. **Filter.** `filter_musicxml` removes everything from the MusicXML that is not drawn (lyrics, titles, harmonies, directions other than hairpins; dynamics and expression words can be kept on request). Verovio then only leaves room for what appears in the image.
2. **Engrave.** Verovio loads the filtered file and returns the page as SVG. System breaks are taken from the source, header and footer are dropped, and a fixed `xmlIdSeed` makes the run reproducible.
3. **Read the SVG.** `walk` traverses the SVG, turns the nested translations into absolute coordinates and yields every element with its class path (`note`, `stem`, `beam`, `staff`, `barLine` and so on) and the id of its note or chord.
4. **Translate.** `use` elements refer to SMuFL code points (for example `E0A4`, the black notehead); a table maps them to the matching handwritten symbol. `path` elements are staff lines, stems, barlines and slurs, `polygon` elements are beams, `ellipse` elements are dots. The centre of each printed glyph is taken from Verovio's Leipzig font, so that the handwritten symbol sits in the same place.
5. **Distort and draw.** `Warp` moves staff lines and notes together, so every pitch is preserved. `Hand` draws stem length, slant and distances from distributions measured on real writers. `Pen` places real cut-outs and free pen strokes. Finally the ink is put on synthetic paper.
6. **Check.** The drawn symbols are counted against the target (notes, rests, accidentals, slurs, articulation). Clef, key and time signature at the start of the system are read from Verovio's SVG and compared with the target. A system that does not pass is discarded.

Built on top of this:

- **Historical hands.** A second glyph set from handwritten pages of UFAL.OmniOMR, one writer's hand per book.
- **Measured writing habits.** Stem length and slant, where the stem meets the notehead, the distance of accidentals, the slant of barlines: measured per writer and used as distributions when drawing.
- **Anton Bruckner's hand.** Symbols and habits from an autograph (Symphony No. 6, WAB 106), with its own ink, rising beams and stems that reach through the beam.
- **Dynamics and expression words.** As a whole word in the same hand, assembled from that hand's letters, taken from a related hand, or as a fallback in a computer script font.

## Files

The code, its comments and its identifiers are in German.

| File in `prototype/` | Purpose |
|---|---|
| `verovio_handwriting.py` | The renderer: filter MusicXML, engrave with Verovio, read the SVG, draw in handwriting. |
| `gt_2_rendern.py` | Render many systems and check them against the target. Each system runs in its own process with a time and memory limit, because Verovio can crash. |
| `gt_4_wechsel.py` | Remove entries whose target names a time, key or clef change that Verovio does not draw. |
| `varianz_messen.py` | Measure writing habits on MUSCIMA++ and compare them with the prototype. |
| `zeichensatz_omniomr.py` | Build the glyph set of historical hands from UFAL.OmniOMR. |
| `worte.py`, `worte_bauen.py` | Collect and draw dynamics and expression words. |
| `bruckner_2_ausschneiden.py` to `bruckner_6_dynamik.py` | Bruckner's hand: cut out symbols, measure habits, draw systems and whole pieces in his handwriting. |
| `pfade.py`, `pfade_beispiel.json` | Where datasets and working folders are on your machine (see below). |

## Status and usage

The code is a working state, not a finished tool. It ran with Python 3.12, Verovio 6.4.1 and OpenCV 5.1.0. For installing Smashcima see the main project; in addition you need `pip install verovio==6.4.1`.

The simplest call draws a MusicXML file page by page in the hand of a MUSCIMA++ writer. It needs nothing beyond Smashcima and Verovio; Smashcima downloads MUSCIMA++ and the paper textures on first use.

```bash
# once: measure the writing habits of the MUSCIMA++ writers -> prototype/out/varianz_echt.json
.venv/bin/python prototype/varianz_messen.py echt

.venv/bin/python prototype/verovio_handwriting.py docs/assets/tutorial-1/lc5003150.musicxml OUTDIR --seed 1
```

For every page this writes the handwritten image (`*_hand_N.png`), Verovio's print (`*_print_N.svg`) and a check image with the noteheads marked (`*_check_N.jpg`), plus the filtered MusicXML that serves as ground truth (`*_gt.musicxml`).

**Historical hands** need the UFAL.OmniOMR dataset (part of MusiCorpus v1.0, CC BY-NC-SA 4.0), which you have to obtain yourself; it is not included here. Tell the scripts where it is and build the glyph set once. The build uses the handwritten pages of the training split that the dataset itself defines (`splits.book-consistent.json`) and lists the books it found; one book is one writer's hand.

```bash
export OMNIOMR=/path/to/musicorpus_v1.0/UFAL.OmniOMR

# once -> prototype/out/zeichensatz_omniomr.pkl and varianz_omniomr.json
.venv/bin/python prototype/zeichensatz_omniomr.py

# omni: followed by the beginning of a book id
.venv/bin/python prototype/verovio_handwriting.py docs/assets/tutorial-1/lc5003150.musicxml OUTDIR --seed 1 --writer omni:dd8e
```

Everything beyond that needs material that is **not** part of this repository and that we cannot publish, because it consists of cut-outs from manuscripts or comes from other projects: Bruckner's hand (scans and detection results), the words, and the lists of systems that `gt_2_rendern.py` renders. These scripts are published as a reference for how the images were made; they have been run against our data, but you cannot run them as they are.

The repository contains no paths to datasets. The scripts read them from environment variables or from `prototype/pfade_lokal.json`: copy `prototype/pfade_beispiel.json` to that name and enter your own locations. The simplest call needs none of them, the historical hands only `OMNIOMR`.

## Limits

- The layout follows Verovio. Spacing is more regular than that of real writers; the distortion only softens this.
- Verovio limits the beam slope to 10 degrees; for Bruckner's hand it is set to 20.
- Verovio omits time signatures that are given for one staff only, and does not reliably draw key changes when the parts have different keys. Such systems are excluded.
- Systems with symbols that have no handwritten template are excluded, for example 32nd rests.
- Lyrics, figured bass and fingering numbers, abbreviations, deletions and corrections are not drawn.
- Known defect: for 0.2 to 0.35 % of the notes with a stem, the notehead sits too far from the stem. Pitch and order of the notes are correct.
- Whether such images help an OMR model to read real manuscripts has not been shown.

## License and data

The code is licensed under Apache 2.0 like the main project (`LICENSE`). Datasets, scans and the templates cut from them are not included; the licenses of the respective sources apply to them. UFAL.OmniOMR is licensed under CC BY-NC-SA 4.0, and so is the example image at the top of this page, which contains cut-outs from it.
