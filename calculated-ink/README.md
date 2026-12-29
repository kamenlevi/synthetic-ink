# ink-painter: calculated ink

**Paint new ink on real bare papyrus of a CT scan, as much as you like, and know pixel by pixel where it is.**

Only few letters are known in the Herculaneum scrolls. An ink reader that sees the same few strokes again and again learns those strokes. This tool makes new ones. You give it a piece of bare papyrus and any outline, and it changes that papyrus the way real ink changes papyrus. The papyrus is real, the ink is calculated, and every stroke is new.

![One piece of bare papyrus and one outline, painted six times: six different inks](figures/many_inks.png)

*One piece of papyrus, one outline, six inks. Top: the papyrus as the painter's hand leaves it without ink. Middle: with ink. Bottom: what the ink changed (red = brighter, blue = darker). Three layers at the written face of PHerc 0139, ink of twice the ordinary strength.*

Like most real ink in these scrolls, it is hard to see with the naked eye. You get three things back: the stack with ink, the same stack without ink, and the answer key.

## Does it work?

**In part. It teaches a small reader something, but clearly less than real ink does, and a good reader hardly sees it.**

![Scores of a good reader on painted and real ink, and of small readers taught on them](figures/does_it_work.png)

**Does a small reader learn from it?** Judged once on 486 real strokes from ten windings nobody had learned from; small readers, three starts, 97.5 % ranges; .50 is guessing.

| the small readers learned from | score |
|---|---|
| 90 real strokes | .665 [.633, .692] |
| calculated ink alone, 3,000 windows on 1,054 real bare places | **.595** [.562, .625] |
| half real strokes, half calculated ink | **.649** [.621, .682] |
| half real strokes, half the same papyrus without paint | .608 [.576, .642] |
| all 887 real strokes (one start) | .669 [.640, .701] |

Calculated ink alone is clearly less than 90 real strokes, but above guessing. Half and half shows no gain over the real strokes. The painted half does teach more than the same papyrus unpainted: +.041 [+.026, +.057], in each of the three starts. And these readers were full at 90 strokes: all 887 taught them no more, so the test had no room to show a gain.

**Does a good reader see it?** The reader that won the First Letters prize hardly sees the calculated ink: .56 at ordinary strength, .61 with strengths from .7 to 3.5. Real ink of the same windings: .84. Guessing: .50.

**Is every stroke new?** Outline, kind of ink, strength and noise are drawn by lot every time. We slid 100 painted strokes over all 887 real ones: the best likeness was .334 in the middle and .450 at most, for real strokes of other windings .341 and .454. So none is a copy. This doesn't say that they look like real ink.

## What ink does to papyrus

We measured 887 real strokes of three open scrolls (PHerc 0139: 556, PHerc 0009B: 306, PHerc 0841: 25). For every stroke we compared the ink with the bare papyrus right beside it: the brightness in every layer, and the fine pattern, that is how strong every wave is in each of 17 layers and how all pairs of layers hang together.

![Brightness and fine pattern under ink against bare papyrus, by depth, for two scrolls](figures/what_ink_does.png)

*Middle of all strokes of a scroll; shaded: 95 % range, with the segments drawn again. One layer is about 9 µm. PHerc 0841 has too few strokes for a line of its own.*

- **Ink is a little brighter:** 2 to 5 greys of 255, from the written face some 5 to 8 layers into the sheet.
- **It hardly changes the fine pattern:** at most 7 % in any layer. And not in the same way everywhere: right under the face the pattern gets about 6 % stronger in PHerc 0009B and a little weaker in PHerc 0139.

That is why ink is so hard to see here. And it is why the painter mixes many kinds of ink: what is true for one scroll isn't quite true for the next.

![Six places with real ink, six bare places, and the same six places with painted ink](figures/real_beside_painted.png)

*PHerc 0139, all places drawn by lot. Top: real ink. Middle: bare papyrus. Bottom: the same papyrus with painted ink. The corners mark the square of 48 pixels with most ink. By eye there is no ink to be seen in any of them, real or painted. Places, to about 10 pixels: `figures/real_beside_painted.json`.*

## Where the painted ink comes from

For each of the 887 strokes the package holds one small set of numbers: what ink changed there, and nothing else. No pixel of a scan, no outline and no letter is in it.

**Every new stroke is painted in five steps:**

1. The painter measures the fine pattern of *your* papyrus.
2. It draws a new kind of ink by lot, somewhere between two of the 887, with a strength by lot.
3. Inside the outline it changes your papyrus in that way. Of all steps that give the wanted pattern it takes the smallest one, so every fibre stays where it lies.
4. It adds ink's grey, layer by layer, a little uneven, and lets every stroke fade out with an edge of its own.
5. Under real ink the papyrus's own pattern runs on with .84 of its strength in the front layers, not with all of it. This small missing share is drawn anew over the *whole* window, ink and bare alike, so that nothing in the making tells ink from bare papyrus.

With an empty outline nothing changes: `inked` and `bare` are then the same to the last grey.

## What speaks against it

- **It doesn't take the place of real ink.** If you have marked strokes, teach with those first.
- **Something is missing in it.** Its averages are nearly those of real ink, and the good reader still makes only a third of the step that real ink gets. What readers go by isn't in these averages, and we don't know yet what it is.
- **It isn't ink out of nothing.** It knows 887 real strokes, and its papyrus is real.
- **How much the inks differ from one another, our test can't tell.** Bare papyrus passed it too.
- **It knows the ink of three scrolls.** If ink does something else in your scroll, measure that first, see below.
- **It paints patterns, not shapes.** Cracks, flakes or a raised crust, where ink shows such things, don't come out of it.
- **The strengths.** 1 is the ordinary ink of these scrolls. Without `--strength` the painter draws from .7 to 3.5, half of the strokes above 1.6. We chose that range after an ink reader had answered on a tuning set, not from the scans alone.
- **The edge of real ink could not be measured** in these scans: it can't be told from the papyrus's own ups and downs. So the painter draws an edge by lot for every stroke, half way 2 to 12 pixels outside the outline, and the key leaves 20 pixels round every outline open.
- **The marks behind the 887 strokes** were made by ink networks on the finer 2.4 µm scans, not by a person.

## Run it

```
pip install -r requirements.txt
python -m ink_painter paint examples/papyrus/piece1.tif examples/outline.tif --out out
```

That takes a few seconds. With `-n 10` you get ten different inks in the same outline.

| file | what it is |
|---|---|
| `inked.npy` | the papyrus with ink |
| `bare.npy` | the same papyrus from the same hand, without ink |
| `key.npy` | 1 = ink, 0 = bare, 255 = not sure. Leave 255 out of training |
| `ink.json` | the lot: which two strokes the kind of ink lies between, and its strength |

**Training windows, as many as you like** (one or two seconds each on one core):

```
python -m ink_painter windows examples/papyrus/*.tif -n 100 --out windows.npz
```

Without `--maps` the outlines are pen strokes made up by lot. With `--maps` they are cut out of your own label maps (1 = ink, 0 = bare, 255 = not sure). **Give it a lot of different bare papyrus.** The four pieces here are only an example; our test used 1,054 places.

From Python:

```python
from ink_painter import Painter
painter = Painter()
p = painter.paint(stack, outline, seed=1)          # another seed, another ink
p.inked, p.bare, p.key, p.info

from ink_painter.windows import windows
for inked, bare, key, info in windows(stacks, n=10000):
    ...
```

**Input:** 17 layers of about 9.4 µm along the sheet's normal, the sheet in the middle, the written side towards high layers; `.npy`, `.npz`, `.tif`, a folder of layer TIFFs or OME-Zarr (`pip install zarr`); 8 or 16 bit, 0 = no data. Choose the layers with `--layers FROM TO`; if the written side looks to low numbers, give `--side -1`. Windows may be 64 to 640 pixels wide.

## The ink of your own scroll

If some ink is marked in your scroll, measure it and paint with that. In our tests on Paris 4 this mattered most: an earlier painter whose look was measured on the scroll's own clear ink taught a strong reader better than our older paint (+.087 [+.058, +.117] on 379 letters, +.086 on all 742; raw answer, 0 = no gain; one scroll, best of three paints), and with the look of another scroll it gained nothing.

```python
from ink_painter import Painter
from ink_painter.measure import measure
kinds = measure([(stack, inkmap), ...], scroll="my scroll")     # 25 strokes or more, about 160 px wide
painter = Painter(kinds)
painter.paint(stack, outline)
```

The same steps made the 887 kinds that come with the painter.

## How it was tested

- The painter was frozen, and the words, bars and judges were written down, before the first look. Each question was asked once.
- Every count was made twice, by two separate programs.
- In the search for copies we hid 20 real strokes, moved, turned and with new greys. It found all 20.
- `python tests/test_ink_painter.py` runs 12 checks with known answers in about a minute. One of them paints strong ink of one scroll, measures it like real ink, and has to find that scroll's change again.
- `python figures/make_figures.py` draws the first two figures, `figures/make_results.py` the one with the scores; their values lie beside them.

## Data, licences, credits

- **Code:** MIT, see `LICENSE`.
- **The measured kinds** (`ink_painter/kinds`) **and the four pieces of papyrus:** made from the [Vesuvius Challenge open data](https://scrollprize.org/data), CC BY-NC 4.0. `ink_painter/kinds/places.csv` names the public segment and place of every measured stroke, `examples/papyrus/SOURCES.json` the four pieces.
- **The reader in the test:** `studio-softloss-20261023` by Priyank Aranke, winner of the First Letters prize ([code](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), MIT; weights CC BY-NC 4.0). It is not shipped here.
- The smallest change between two patterns is the optimal transport between Gaussian fields (Olkin and Pukelsheim, 1982).
- An AI assistant (Claude) helped to write the code, the tests and this page.
