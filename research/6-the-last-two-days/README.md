# 6. The last two days: mixed ink again, and painters 11 and 12

28 and 29 December 2026. Real ink cut anew, summed or moved whole and taught to small readers; what ink changes on 887 strokes; painters 11 and 12 and their tests.

| | Test | Kind | Outcome |
|---|---|---|---|
| 6.1 | [Moved real ink that was mostly its own copy](#moved-ink-that-was-its-own-copy) | mixed ink | test was faulty |
| 6.2 | [Cut anew, moved whole or left at home](#cut-moved-or-left-in-place) | teaching test | not shown |
| 6.3 | [More real ink from more places helped](#more-real-places-helped) | teaching test | not shown |
| 6.4 | [Mixing two inks wears the pattern away](#sums-of-two-inks) | mixed ink | worked in part |
| 6.5 | [What ink changes, measured on 887 real strokes](#what-ink-changes-in-887-strokes) | what ink does | worked |
| 6.6 | [Painter 11: noise with the statistics of ink](#painter-11-tuning) | calculated ink | worked in part |
| 6.7 | [Painter 12: does a good reader see its ink?](#painter-12-seen) | what readers see | did not work |
| 6.8 | [Painter 12: does calculated ink teach a reader?](#painter-12-teaches) | teaching test | worked in part |
| 6.9 | [Is any painted stroke a copy of a real one?](#painter-12-no-copies) | measuring tool | worked |
| 6.10 | [A test of variety that bare papyrus passed too](#painter-12-variety-void) | measuring tool | test was faulty |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="moved-ink-that-was-its-own-copy"></a>

## 6.1 Moved real ink that was mostly its own copy

*Mixed ink · 28 December 2026 · test was faulty · withdrawn*

**We asked:** Can a real stroke be laid on fresh papyrus so that a strong reader sees no difference?

**What we did:** Whole real strokes, with their rim and every pixel of their crop that is not surely bare, were laid on bare papyrus from another place. The new papyrus was bent to the depth of the old sheet and brought to its greys and grain, and the seam followed the cheapest cut 8 to 16 px outside the stroke. The reader that won the First Letters prize scored them.

**What came out:** The reader scored exactly the same on the moved strokes and on the same strokes at home, .862 and .862 on 106 places (.5 = guessing). That was no proof: the stroke brings its old surroundings along, and 82 % of what the reader sees there is a plain copy.

**Numbers:**

- moved and at home, 106 places: **.862 and .862**
- share that is a plain copy: **82 %**

**Told with it:** The test compared a picture mostly with itself. Only strokes with new outlines count, and those can still be told from real ones.

**Take away:** Before you write "as good as real", work out how much of the judged window is a plain copy.

**Later:** The tool in mixed-ink/ is tested on new outlines instead.

**Programs:** [sameink/final.py](programs/sameink/final.py) (lays a whole real stroke on fitted bare papyrus); [sameink/home.py](programs/sameink/home.py) (the same stroke in its own place, for comparison); [sameink/seam.py](programs/sameink/seam.py) (finds the cheapest cut between two pieces); [sameink/fit.py](programs/sameink/fit.py) (bends the new papyrus and fits its greys and grain); [sameink/shape.py](programs/sameink/shape.py) (fills a new outline with patches of real ink); [sameink/tell.py](programs/sameink/tell.py) (can plain numbers tell made from real strokes?); [sameink/tell2.py](programs/sameink/tell2.py) (the same with 136 numbers); [sameink/mkhosts.py](programs/sameink/mkhosts.py) (collects bare places)

---

<a id="cut-moved-or-left-in-place"></a>

## 6.2 Cut anew, moved whole or left at home

*Teaching test · 28 to 29 December 2026 · not shown · counted twice*

**We asked:** Does a small reader learn more from real strokes that were cut anew or moved than from the same strokes in their own place?

**What we did:** Small readers learned from nothing on the few known strokes of PHerc 0211, on the same strokes changed in size, turn, bend and greys, and on strokes made from them: three recipes that cut real ink into pieces and joined them in new outlines, and one that moves each real piece whole onto other papyrus. The judge was always real ink of this scroll that the reader had not learned from. All of it is real ink, cut or moved; two programs marked the strokes, no person drew them.

**What came out:** The first try went clearly worse than the same strokes at home, .57 against .67 (.5 = guessing); half of its windows held no ink. Two better recipes still came out lower, .651 against .672 and .630 against .678, neither clearly by the rule fixed before. Moved whole the ink came out level: .719, against .726 at home and .729 at home but changed in that way. Not clearly less, and not more. The First Letters winner's reader saw the strokes of the last cut recipe well, .947 against .925 for the real ones, and still they taught no better.

**Numbers:**

- first try, made strokes against the same at home: **.572 against .673**
- first cut recipe less the same ink at home: **-.021** [-.063, +.004]
- second cut recipe less the same ink at home: **-.048** [-.087, +.007]
- mean of three judges: at home, at home and changed, moved whole: **.726 .729 .719**
- moved whole less at home: **-.007** [-.026, +.014] (98.3 %)
- the winner's reader on the last cut recipe, and on the real strokes: **.947 and .925** [.924, .964] for the first

**Told with it:** We had seen these places before and changed the recipe in between, so this is no blind test. The readers are small, with 500 steps each and three to five starts.

**Take away:** Moving real ink does no harm that we could see, and other papyrus under it brings nothing that we could see. Cutting and joining cost a little.

**Programs:** [sameink/ink211/lay7.py](programs/sameink/ink211/lay7.py) (first recipe: one main piece of real ink, the rest filled with others); [sameink/ink211/lay11.py](programs/sameink/ink211/lay11.py) (second recipe: three parts from different pieces, then bent); [sameink/ink211/lay3n.py](programs/sameink/ink211/lay3n.py) (shared parts of all these recipes); [sameink/ink211/swap.py](programs/sameink/ink211/swap.py) (moves each real piece whole, nothing cut or bent); [sameink/ink211/reader211s.py](programs/sameink/ink211/reader211s.py) (the small reader and its lessons); [sameink/ink211/count211.py](programs/sameink/ink211/count211.py) (the count of the first look); [sameink/ink211/count5.py](programs/sameink/ink211/count5.py) (the count of the last look)

---

<a id="more-real-places-helped"></a>

## 6.3 More real ink from more places helped

*Teaching test · 28 to 29 December 2026 · not shown · first look*

**We asked:** What made a small reader better, if not made ink?

**What we did:** The same small reader was taught with real strokes from one place of a scroll or from three places, and asked on real strokes from places it had not learned from.

**What came out:** With three places instead of one it rose on every judge: .689 to .764, .664 to .710 and .678 to .714 (.5 = guessing).

**Numbers:**

- three judges, from one place to three: **.689 to .764**

**Told with it:** Seen beside the planned question, in one count, without a filed verdict. On PHerc 0139, 887 real strokes of three scrolls taught no more than 90 (.669 and .665). So "more places" is a hint, and "more ink" isn't shown.

**Take away:** It is worth a test of its own: real ink from more places may teach more than more ink from the same place.

**Programs:** [sameink/ink211/reader211s.py](programs/sameink/ink211/reader211s.py) (the small reader and its lessons)

---

<a id="sums-of-two-inks"></a>

## 6.4 Mixing two inks wears the pattern away

*Mixed ink · 28 December 2026 · worked in part · counted twice*

**We asked:** Can new ink be made as the sum of two real inks?

**What we did:** The fine patterns of two real strokes were added with weights that keep the strength, and laid on bare papyrus. The First Letters winner's reader scored them beside the same real ink in its own place, on 157 strokes of PHerc 0139 it had never learned.

**What came out:** It scored .823 on the sums and .849 on the ink at home: .026 less (.5 = guessing). The filed word was: mixing wears the pattern away, only just.

**Numbers:**

- sums less the same ink at home: **-.026** [-.048, -.007]
- share of the first stroke's pattern that stays: **.80**

**Told with it:** One look with one reader. It says nothing about whether such strokes teach.

**Take away:** A sum keeps .80 of the first stroke's pattern, as its weight says, so it is new only in part, and a reader sees it a little less well than the ink at home.

**Programs:** [sameink/ink211/lay8.py](programs/sameink/ink211/lay8.py) (kind "new": every spot is the sum of two real pieces); [sameink/ink211/run139.py](programs/sameink/ink211/run139.py) (runs it on PHerc 0139); [sameink/ink211/bank139.py](programs/sameink/ink211/bank139.py) (packs the strokes nobody had learned from)

---

<a id="what-ink-changes-in-887-strokes"></a>

## 6.5 What ink changes, measured on 887 real strokes

*What ink does · 29 December 2026 · worked · counted once*

**We asked:** What does ink change in the scan, compared with the bare papyrus right beside it?

**What we did:** For 887 real strokes of PHerc 0139 (556), 0009B (306) and 0841 (25) we compared ink with the bare papyrus round it: the brightness in each of 17 layers, and the full statistics of the fine pattern, that is how strong every wave is in each layer and how all pairs of layers hang together.

**What came out:** Ink is 2 to 5 greys of 255 brighter, from the written face some 5 to 8 layers in. The fine pattern changes by at most 7 % in any layer, and not in the same way in each scroll.

**Numbers:**

- brightness of ink over bare papyrus, greys of 255: **2 to 5**
- largest change of the fine pattern in any layer: **7 %**

**Told with it:** These are averages over whole strokes. The marks behind the strokes were made by ink networks on finer scans, not by a person.

**Take away:** Averages of ink are small. A painter that gets them right can still miss what a reader goes by.

**Later:** Painter 12, built from these numbers, was hardly seen by a good reader; see below.

**Programs:** [painter11/stats11.py](programs/painter11/stats11.py) (measures brightness and the full fine pattern of every stroke); [painter11/shape11.py](programs/painter11/shape11.py) (puts the measured kinds of ink together); [painter11/edge11.py](programs/painter11/edge11.py) (tries to measure the edge of real ink)

---

<a id="painter-11-tuning"></a>

## 6.6 Painter 11: noise with the statistics of ink

*Calculated ink · 28 to 29 December 2026 · worked in part · first look*

**We asked:** If a pattern drawn by lot gets the statistics of real ink, does a good reader take it for ink?

**What we did:** Painter 11 draws noise, gives it the measured statistics of real ink in all 17 layers and lays it on real bare papyrus. Nothing of a scan's own pattern goes into the ink. We tried strengths, kinds of ink and wave lengths on a tuning set of 105 strokes of PHerc 0139 and asked the First Letters winner's reader.

**What came out:** It scored .685 on this ink, .600 on the same papyrus painted without ink and .776 on real ink (.5 = guessing). Three times the strength gave .728. A version that also drew broad waves reached .871, more than real ink. We dropped it because most of that came from cloudy greys that real ink doesn't have.

**Numbers:**

- paint, papyrus painted without ink, real ink: **0.685 0.600 0.776**
- three times the strength: **0.728**
- with broad waves: **0.871**

**Told with it:** This was tuning: the same 105 strokes were asked again and again, so the best numbers flatter.

**Take away:** A paint can score higher than real ink for a wrong reason. Look at what the score comes from before you keep it.

**Later:** Painter 12 took its place: it changes the papyrus's own pattern instead of drawing over it, and has no broad waves.

**Programs:** [painter11/paint11.py](programs/painter11/paint11.py) (painters 11 and 12: draws or changes the pattern, lays the ink); [painter11/row11.py](programs/painter11/row11.py) (paints a row of test strokes); [painter11/setup11.py](programs/painter11/setup11.py) (prepares places, outlines and bare papyrus once); [painter11/score11.py](programs/painter11/score11.py) (scores the rows with the reader); [painter11/var11.py](programs/painter11/var11.py) (how different are the strokes?); [painter11/flow11.py](programs/painter11/flow11.py) (the older learned painter on the same strokes)

---

<a id="painter-12-seen"></a>

## 6.7 Painter 12: does a good reader see its ink?

*What readers see · 29 December 2026 · did not work · counted twice*

**We asked:** Does the reader that won the First Letters prize take painter 12's strokes for ink?

**What we did:** Painter 12 changes the fine pattern of real bare papyrus the way ink changes it, and adds ink's grey by depth. The reader was asked once: 150 painted strokes and 411 real ones, on eight windings of PHerc 0139 it had never learned.

**What came out:** Hardly. It scored .562 on ink of ordinary strength and .611 with strengths from .7 to 3.5, against .844 on real ink of the same windings (.5 = guessing).

**Numbers:**

- real ink of the same windings: **0.844** [0.795, 0.883]
- painted, ordinary strength: **0.562** [0.504, 0.624]
- painted, strengths .7 to 3.5: **0.611** [0.547, 0.673]

**Told with it:** One reader, one scroll, one look. The range of strengths was chosen after a reader had answered on a tuning set.

**Take away:** The averages of this ink are nearly right, and the reader still sees only a third of the step that real ink makes. What it goes by is not in these averages.

**Programs:** [painter11/look12.py](programs/painter11/look12.py) (paints the strokes, asks the reader and counts; also the search for copies); [painter11/packs12.py](programs/painter11/packs12.py) (packs judge and real strokes)

---

<a id="painter-12-teaches"></a>

## 6.8 Painter 12: does calculated ink teach a reader?

*Teaching test · 29 December 2026 · worked in part · counted twice*

**We asked:** Does a small reader learn from calculated ink to see real ink?

**What we did:** Small readers learned from nothing on five kinds of food, 500 steps each, three starts: 90 real strokes; 3,000 painted windows on 1,054 real bare places; half real and half painted; half real and half the same papyrus without paint; all 887 real strokes (one start). The judge was 486 real strokes from ten windings of PHerc 0139 nobody had learned from. The words and bars were fixed before.

**What came out:** Calculated ink alone taught them to see real ink above guessing, .595, but clearly less than 90 real strokes, .665 (.5 = guessing). Half and half gave .649, so no gain over the real strokes is shown. The same half as bare papyrus gave .608, so the painted half does teach something. All 887 real strokes gave .669: these readers were full at 90, and the test had no room to show a gain.

**Numbers:**

- 90 real strokes: **.665** [.633, .692]
- calculated ink alone: **.595** [.562, .625]
- half real, half painted: **.649** [.621, .682]
- painted half against the same papyrus unpainted: **+.041** [+.026, +.057]
- all 887 real strokes, one start: **0.669** [0.640, 0.701]

**Told with it:** 97.5 % ranges. The painter knows 887 real strokes and paints on real papyrus, so this is not "ink out of nothing". The readers are small.

**Take away:** First show that your reader gets better from more real ink. If it doesn't, it can't show that made ink adds anything.

**Programs:** [painter11/paint11.py](programs/painter11/paint11.py) (the painter (paint12)); [painter11/food12.py](programs/painter11/food12.py) (paints the 3,000 windows and their bare twins); [painter11/hosts12.py](programs/painter11/hosts12.py) (collects the bare places); [painter11/packs12.py](programs/painter11/packs12.py) (packs the judge and the real strokes); [painter11/pack12b.py](programs/painter11/pack12b.py) (joins the painted parts into one food); [painter11/reader12.py](programs/painter11/reader12.py) (the small reader and its lessons); [painter11/count12.py](programs/painter11/count12.py) (the count with the words fixed before)

---

<a id="painter-12-no-copies"></a>

## 6.9 Is any painted stroke a copy of a real one?

*Measuring tool · 29 December 2026 · worked · counted twice*

**We asked:** Is a painted stroke hidden somewhere in the 887 real strokes it was measured on?

**What we did:** Every painted stroke was slid over all 887 real ones, all four ways round, and the best likeness of the fine pattern was kept. As a blind check, 20 real strokes were moved by half a pixel, given new greys and turned, and hidden among the others. As a yardstick, 100 real strokes of other windings went through the same search.

**What came out:** No painted stroke is a copy. The best likeness of 100 painted strokes was .334 in the middle and .450 at most; for 100 real strokes of other windings it was .341 and .454. All 20 hidden copies were found, the lowest at .92.

**Numbers:**

- best likeness of painted strokes, middle and highest: **0.334 0.450**
- real strokes of other windings, middle and highest: **0.341 0.454**
- hidden copies, lowest: **0.92**

**Told with it:** It shows that the strokes are new. It doesn't show that they look like real ink.

**Take away:** Hide known copies in your search first, so that "nothing found" means something.

**Programs:** [painter11/look12.py](programs/painter11/look12.py) (the search for copies is in here)

---

<a id="painter-12-variety-void"></a>

## 6.10 A test of variety that bare papyrus passed too

*Measuring tool · 29 December 2026 · test was faulty · void*

**We asked:** Do painted strokes differ from one another as much as real strokes do?

**What we did:** We described 150 painted and 160 real strokes by 46 plain numbers each and asked how much of the real spread the painted ones cover. The bar was fixed before the look.

**What came out:** The painted strokes passed the bar, and so did the same windows without any ink (.84, bar .80). So the test measured the papyrus, not the ink, and its word is void. In plain grey, grain and roughness the ink's own spread came out as a third of real ink's, but anything from a tenth to double fits.

**Numbers:**

- the same windows without ink: **.84**

**Told with it:** No statement about variety follows from it, for or against.

**Take away:** Ask every test of made ink what plain bare papyrus scores before you set its bar.

**Programs:** [painter11/look12.py](programs/painter11/look12.py) (the 46 numbers and the count)
