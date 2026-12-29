# painted-ink: mixed ink

**Lay real ink on fresh, bare papyrus of a CT scan, and know pixel by pixel where it is.**

Ink in the Herculaneum scrolls is faint, and nobody has a perfect answer key for it. This tool makes one. You give it a piece of bare papyrus and any outline. It lays **real ink** from another place of a public scroll into the outline, fills what is left open with one to three more pieces, and joins them along the lines where both sides differ least. You get three things back: the stack with ink, the same stack without ink, and the mask.

**What it is good for:**

- Test an ink reader on twins: the same place with ink and without.
- **Make training windows with an answer key. In our tests they taught no better than real strokes, see below.**
- Put ink in a shape you choose, on papyrus you choose.

## Does a good reader see this ink?

**Yes, as well as in its own place.** We gave our strokes to the model that won the First Letters prize. On 105 places it scores **.900 on our strokes and .892 on the same ink in its own place** (difference +.008, 95 % range -.013 to +.028). Bare papyrus laid in the same way scores .556 (PHerc 0139 .592, PHerc 0009B .501), so most of it comes from the ink, not from the laying.

**About nine tenths of the ink in a stroke is one real stroke's own scan, untouched** (PHerc 0139 .86, PHerc 0009B .94), and 45 of the 105 strokes are one piece of ink cut to a new outline. So equal scores show that cutting and laying don't spoil the ink for this model. They don't show that the program can make ink.

The real strokes whose outlines we used score .824. Ours score higher, but that isn't better ink: the program picks donors that cover the outline well, and those are strong strokes.

**And it still isn't the same as real ink.** Simple programs, trained for nothing else, tell our strokes from real ones (up to .77; .5 would be guessing).

![The model's scores for real ink, for the ink we laid, and for bare papyrus laid the same way](figures/scores.png)

A pixel of ink should get a higher answer than a pixel of bare papyrus. These 105 places were drawn by lot and looked at three times, each time with another recipe or with other crops left out; the recipe was tuned elsewhere and frozen before the last look. No place dropped out.

### All 105 places

![Every place of the test: the model's answer on the real stroke, on our stroke, and on the same papyrus without ink](figures/all_places.png)

Nothing is left out. We count a stroke as seen if the model's mean answer inside the outline is above .5:

| | places | real strokes seen | our strokes seen | the same ink seen in its own place | "seen" without any ink |
|---|---|---|---|---|---|
| PHerc 0139 | 60 | 45 | 55 | 55 | 15 |
| PHerc 0009B | 45 | 20 | 25 | 27 | 4 |
| **all** | **105** | **65** | **80** | **82** | **19** |

At 51 places the model sees both the real stroke and ours. The last column counts against us: all 19 of these places are among our 80, so there the model saw ink before we laid any. The groups are sorted by the answer on the real stroke, so real strokes are darkest at the top of each scroll.

### Six of them, close up

Drawn by lot, with the CT scan beside the model's answer:

![Six examples drawn by lot: real ink, the ink we laid, and the same place without ink](figures/by_lot.png)

Dark = the model says ink. The orange line is the outline. In the fourth row the model sees the real stroke and ours only weakly. In the last two rows it is the other way round.

**What speaks against it:**

- **It is stronger than the average real stroke**, see above. A reader that learns from it sees few faint strokes.
- **It has little variety.** The library holds 13 pieces of ink for PHerc 0139, 25 for PHerc 0009B and 6 for PHerc 0841. A reader taught on many such windows meets the same few pieces again and again. You can add your own.
- **It can be told from real ink.** The programs find it in the stroke as well as in the papyrus round it. In some places you can see the join with your own eyes.
- **It is real ink cut anew, not new ink.** None of it is from the stroke it is compared with.
- **The strokes come out wide.** Ink reaches about 10 pixels (0.1 mm) beyond its mark, so it is laid that much wider than your outline. The key leaves 20 pixels round the outline open. Small gaps inside a letter fill up.
- **The reader knows these scrolls.** It was trained on them, and on most of these strokes. So its answers are friendly to both sides alike.
- **Don't expect it to replace real ink in training.** With the strokes of the version before, a small reader scored .69 on real ink it had never met (taught on real strokes .69 to .70, plain greys .55), in a single start. With this version nobody has tried. On another scroll we tried two recipes, the first much like this one, with five starts each, on real ink the reader had never met. Neither taught better than the same real strokes in their own place; both came out a little lower. When the real strokes were varied in the same way as ours (size, turn, bend, greys), the first recipe was clearly behind. Adding its strokes to the real ones brought nothing we could show. An earlier try, where half of our windows held no ink, went worse still. One other way came out level with real ink: each real stroke moved whole onto other papyrus, with nothing cut, bent or given new greys. It wasn't better either, and this tool doesn't do it in just that way.
- The test covers two scrolls, and only papyrus of the ink's own scroll. Its outlines are those of real strokes; no letters were built. The library also holds ink of a third scroll, PHerc 0841, which was not tested with this recipe.
- The ink in the library was marked by a network on a finer scan, not by a person.

## Run it

```
pip install -r requirements.txt
python -m painted_ink bank
python -m painted_ink paint examples/pieces/piece1.tif examples/outline.tif --scroll 0139 --out out
```

`bank` runs once. It builds a small library of real ink on your disk, `bank.npz`. No ink is shipped here: the program loads 44 small crops and their ink maps from the public Vesuvius Challenge store, about 140 MB and a minute or two in all. For a quick try take `bank --scroll 0139`: 13 crops, about 40 MB, enough for the example here.

`paint` takes some seconds; a piece of 512 x 512 pixels with many strokes takes a minute or two. In `out/` you find:

| file | what it is |
|---|---|
| `inked.npy` | the papyrus with ink |
| `twin.npy` | the same papyrus without ink |
| `key.npy` | 1 = ink, 0 = no ink, 255 = not sure (20 pixels round the outline). Leave 255 out of training |
| `ink_from.json` | which public crops the ink came from |

The twin is not your input byte for byte. The papyrus is first fitted to the ink: bent a little, and brought to the greys and grain of the ink's own papyrus. The twin has had all of that too. Outside the stroke and its open ring both are nearly the same. Under the stroke they differ in more than the ink, because a patch of real ink brings the papyrus it sits on.

A set of training windows:

```
python -m painted_ink windows examples/pieces/*.tif --scroll 0139 -n 20 --out train
```

The outlines are pen strokes made up by lot. `train/inked`, `train/twin` and `train/key` hold the same window under the same number. `windows.json` holds every place and where its ink came from.

**Input:** `.npy`, `.npz`, `.tif`, a folder of layer TIFFs, or OME-Zarr (`pip install zarr`). 8 or 16 bit, layers first, 0 = no data. It needs 17 layers of about 9.4 µm with the sheet near the middle; choose them with `--layers FROM TO`. If the written side looks to low layer numbers, give `--side -1`.

**Your own ink:** `bank --own STACK.tif INKMAP.tif` adds strokes you have marked yourself (0 = bare, 255 = ink).

From Python:

```python
import numpy as np
from painted_ink import load_library, paint
laid, sources = paint(stack, outline, load_library("bank.npz"), np.random.default_rng(0))
laid.inked, laid.twin, laid.key
```

## How it works

1. **The outline is filled with real ink.** The program looks for the crop whose ink fills most of the outline and lies on papyrus like yours. That first patch stays as it was scanned. If something is left open, more patches are brought to its depth, greys and grain and sewn on. Most strokes need one or two. Ink is taken with 10 pixels round its mark, because it reaches that far.
2. **The papyrus is fitted to the ink.** The bare place is bent until its sheet lies as deep as in the ink's crop. Then, spot by spot and in every layer, it gets the greys and the grain of the papyrus that lay 12 to 60 pixels beside the ink at home.
3. **The joins follow the cheapest cut.** Between two patches, and between ink and papyrus, the program finds the line along which both sides differ least. Then fine grain is joined over a hair and broad shades over a wide band.

The code is short: `newshape.py` lays, `cuts.py` joins, `library.py` builds the library.

## Whole strokes, moved

`windows --strokes moved` takes a whole real stroke with its surroundings and joins it into new papyrus further out. (`realink.py`; an older and simpler fit.) It looks perfect, and the model scores it exactly like the original (.862 and .862 on 106 places). **That is no wonder and no proof:** the stroke brings its old surroundings along, and 82 % of what the model sees there is a plain copy. Use it when you want whole strokes, but don't count it as new papyrus.

## If nobody has marked any ink in your scan

Then take [calculated ink](../calculated-ink), or a simpler second choice that lies here, a calculated film:

```
python -m painted_ink film STACK OUTLINE --out out
```

It lays a thin film of matter on the written face and passes it through the scan's own response. In our teaching tests, two simple readers learned from it 96 to 108 of 100 of what real ink teaches on PHerc 0139. A network that sees the image learned only 62 and 38, and on three other scrolls the film fell short too (82, 72, and 53 and 42 on Paris 4). `python -m painted_ink look STACK` helps to set it for your scan.

## How it was tested

- The numbers above come from places drawn by lot. A second program, written apart, counted them again from the stored answers.
- The test ran on the very code that lies here. The donors for each stroke were as few as in the library that `bank` builds, 13 and 25, drawn by lot, never from the stroke's own crop.
- `python tests/test_painted_ink.py` runs 22 checks with known answers in under a minute, without a download.
- `python examples/fetch_piece.py --check` compares the four shipped pieces with the public store.
- `python figures/make_figures.py` draws the three figures from the numbers beside it.

## Data, licences, credits

- **Code:** MIT, see `LICENSE`.
- **Scans, ink maps and the pictures cut from them:** [Vesuvius Challenge open data](https://scrollprize.org/data), CC BY-NC 4.0. `painted_ink/places.json` lists every place the library uses, `examples/pieces/SOURCES.json` the four bare pieces, and `figures/all_places.json` and `figures/by_lot_places.json` the places in the pictures.
- **The reader in the test:** `studio-softloss-20261023` by Priyank Aranke, winner of the First Letters prize ([code](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), MIT; weights CC BY-NC 4.0). It is not shipped here.
- The ink maps, and so the outlines in the pictures, were made by ink networks from the 2.4 µm scans, not drawn by a person.
- The cut follows an old idea: Kwatra and others, *Graphcut Textures*, 2003; the join follows Burt and Adelson, *A Multiresolution Spline*, 1983.
- An AI assistant (Claude) helped to write the code, the tests and this page.
