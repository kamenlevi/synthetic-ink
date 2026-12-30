# synthetic-ink: ways to make ink for Herculaneum scans

**Two tools that run today, and what 221 tests say about made ink.**

A network that looks for ink in a rolled-up scroll learns from ink that somebody has marked, and very little is marked. So we tried to make more: ink on real papyrus whose place is known to the pixel. There are two kinds of it.

- **[Calculated ink](calculated-ink):** real bare papyrus, changed the way ink changes papyrus. Every stroke is new.
- **[Mixed ink](mixed-ink):** real ink of public scrolls, cut or moved to other papyrus. It isn't new ink.

![One piece of bare papyrus and one outline, painted six times: six different inks](calculated-ink/figures/many_inks.png)

*Calculated ink: one piece of papyrus, one outline, six inks. Top: bare. Middle: with ink. Bottom: what the ink changed. Like most real ink in these scans it is hard to see by eye.*

## In plain words

**The problem.** The Herculaneum scrolls were burnt in 79 AD and can't be opened. Computers look for the ink in scans of them. They learn that from ink that somebody has already marked, and there is very little of it.

**The idea.** Make more ink ourselves. We put strokes into scans of real bare papyrus, so a computer has more to learn from, and we know exactly where every stroke is.

**What we did, 13 to 29 December 2026**

- We built two tools that anybody can run. One makes new ink. The other moves real ink to other papyrus.
- We ran 221 tests and wrote all of them down, the failed ones too.
- We put 2,816 ready-made examples online, and a network that learned from made ink.

**What the tests show**

- **Made ink can teach.** Small networks that had only seen our made ink learned to spot real ink a little better than by guessing.
- **Real ink teaches better.** In the same test, 90 real strokes did clearly more than our made ink.
- **It has to look like the ink of that scroll.** Made ink with the look of the scroll's own ink taught better than our older kind. A look taken from another scroll didn't help.
- **It hasn't made a strong network better.** The network that won the First Letters prize hardly sees our new ink, and training it further with made ink didn't make it a better reader.

**Our verdict: it might help, but we aren't sure.** Today made ink can't replace real ink. Small networks did learn from it, so with more time and work it could become useful. We haven't proved that. The next step would be ink that looks more like real ink to a strong network.

## What we found

| What holds | And its limit |
|---|---|
| **New ink on real papyrus, as much as you like, with an answer key.** None of 100 painted strokes is a copy of the 887 the painter was measured on. | The reader that won the First Letters prize hardly sees it yet: .56 to .61, real ink .84. |
| **It teaches.** Small readers taught on calculated ink alone learned to see real ink they had never met: .595 [.562, .625]. And the painted half of a lesson taught more than the same papyrus left bare: +.041 [+.026, +.057], in all three starts. | 90 real strokes teach more: .665. Half and half with them brought no gain we could show: .649. |
| **The look of the scroll's own ink counts.** In a short test on Paris 4, painted letters whose look was measured on the same scroll's real clear ink taught a strong reader better than our older paint: +.087 [+.058, +.117] on 379 letters, +.086 [+.051, +.120] on all 742.¹ | One scroll, best of three paints. A look taken from another scroll gained nothing. |
| **Physics can teach a simple reader.** On PHerc 0139 a calculated film taught two simple readers as much as the same number of real ink cells: 108 % [103, 113] and 96 % [92, 100]. | On three other scrolls these readers got 42 to 82 %, and a small network that sees the picture got 62 % here. |
| **Real ink can be laid on other papyrus.** The winner's reader sees it as well as in its own place: .900 and .892. | It taught no better than the strokes it was cut from. |
| **What ink does to papyrus is measured** on 887 strokes of three scrolls: 2 to 5 greys of 255 brighter, the fine pattern changed by 7 % at most. | Ink networks made the marks, not a person. |

*.5 is guessing and 1 is perfect, unless a line says otherwise. Square brackets are ranges.*

*¹ The unit here is the reader's raw answer on a letter less its answer on bare papyrus beside it. The test was planned on all 742 letters; 363 of them, or the bare papyrus they are compared with, touch papyrus we had closed for a later test, by mistake. The number without them was counted afterwards from the stored answers, once.*

![Four small charts: how a good reader sees mixed and calculated ink, and how much a small reader learns from them](figures/results.png)

## Where to go

| You want | Go to |
|---|---|
| new strokes, as many as you like | [calculated-ink/](calculated-ink) |
| real ink on other papyrus, to test a reader on twins | [mixed-ink/](mixed-ink) |
| every kind of ink we made, side by side | [docs/KINDS.md](docs/KINDS.md) |
| every test with its numbers | [docs/RESULTS.md](docs/RESULTS.md) |
| to build a better painter than ours | [docs/LESSONS.md](docs/LESSONS.md) |
| ideas for making ink that we haven't tried | [docs/IDEAS.md](docs/IDEAS.md) |
| the programs behind all of it | [research/](research) |
| 2,816 painted windows, ready to load | [the release page](https://github.com/kamenlevi/synthetic-ink/releases) |
| a strong network that learned from made ink | [its card](docs/MODEL_K128.md) |

## Try it

Calculated ink on a piece of real papyrus that lies here, in a few seconds:

```
cd calculated-ink
pip install -r requirements.txt
python -m ink_painter paint examples/papyrus/piece1.tif examples/outline.tif --out out
```

Mixed ink (the first command loads some 40 MB of real ink from the public scans):

```
cd mixed-ink
pip install -r requirements.txt
python -m painted_ink bank --scroll 0139
python -m painted_ink paint examples/pieces/piece1.tif examples/outline.tif --scroll 0139 --out out
```

Both give you the papyrus with ink, the same papyrus without ink, and the answer key.

## If you make ink yourself

- **Measure the look of ink on the scroll you paint for.** That gave our best painted lesson; the look of another scroll gave nothing.
- **Right averages aren't enough.** Two of our painters matched ink's averages, and readers hardly saw either.
- **Always make a twin without ink, by the same hand.** Bare papyrus that was only moved already looked like ink to a strong reader (.68 to .77).
- **If real letters of the scroll exist, start with them.** To a small reader that knew only other scrolls, paint on the new scroll's papyrus brought +.036 [+.016, +.055] on its faint marks; real letters of that scroll brought +.145.
- **Never centre a training window on the letter.** Our first readers learned where the letter sits, not what ink looks like.
- **Check the labels first.** The public labels of PHerc 0139 and 0814 lie about 9 pixels beside the ink. Moving them made a small reader better (.683 to .703).

The other lessons, each with its test, are in [docs/LESSONS.md](docs/LESSONS.md).

## How it was checked

- **A program looked up every number of the results table, letter by letter, in the file its own test had written.**
- **Each result says how it was counted.** Of 221 results 43 were counted by two separate programs, 82 by one, and 75 are first looks. 21 were withdrawn or turned out void, and they are listed too.
- **Faulty tests are in, with the fault,** so that nobody has to run them again.

## What isn't here

- The scans. The mixed ink tool loads the few pieces it needs from the [Vesuvius Challenge open data](https://scrollprize.org/data).
- Other people's networks, and the weights of our own learned painters.
- One more painter. It was fitted to a roll we keep aside for a test, was built and never tested.
- Names of places inside the programs (they read `PLACE`), and programs that only drive rented machines.
- Any statement about writing in a scroll that is still closed.

## Data, licences, credits

- **Code:** MIT, see [LICENSE](LICENSE).
- **Everything made from scans** (pictures, the measured kinds of ink, the sample pieces, the painted windows): from the [Vesuvius Challenge open data](https://scrollprize.org/data), CC BY-NC 4.0, see [DATA_LICENSE.md](DATA_LICENSE.md).
- **Readers in the tests, not shipped here:** `studio-softloss-20261023` by Priyank Aranke, winner of the First Letters prize ([code](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), MIT; weights CC BY-NC 4.0), and argus3, that is Argus V3 by ruiconte ([code](https://github.com/ruiconte/ink-swarm), MIT).
- An AI assistant (Claude) helped to write the code, to run the tests and to write these pages, under a person's direction.
