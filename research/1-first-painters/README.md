# 1. The first painters

13 to 19 December 2026. We cut texture out of real strokes, let a network fill in outlines, painted with physics, and asked for the first time whether paint teaches a reader.

| | Test | Kind | Outcome |
|---|---|---|---|
| 1.1 | [Cutting real ink texture onto other bare papyrus](#moved-real-ink-texture-painters) | mixed ink | did not work |
| 1.2 | [First realism judge could not see real ink](#realism-judge-without-power) | measuring tool | test was faulty |
| 1.3 | [Claimed depth signs of faint ink did not hold](#faint-label-ink-on-neighbour-sheet) | what ink does | did not work |
| 1.4 | [Real ink added on top, or put in the papyrus's place](#added-on-top-or-put-in-place) | mixed ink | worked in part |
| 1.5 | [Moving bare papyrus makes a strong reader see ink](#moved-blank-papyrus-reads-as-ink) | what readers see | worked |
| 1.6 | [A learned painter that fills letters in papyrus](#learned-inpainting-painter-v4) | learned painter | did not work |
| 1.7 | [Delta painting: add only the change ink makes](#delta-painting-add-only-ink-change) | learned painter | worked in part |
| 1.8 | [Does painted ink help when real ink is scarce](#first-teaching-test-painted-ink-scarce) | teaching test | not shown |
| 1.9 | [Paint tuned until a strong reader likes it](#paint-tuned-until-a-reader-likes-it) | calculated ink | did not work |
| 1.10 | [Two calculated painters never tried on a reader](#random-and-physics-brush-painters) | calculated ink | built, never tested |
| 1.11 | [Do readers place painted letters correctly?](#painted-letter-placement-check) | measuring tool | worked in part |
| 1.12 | [Splitting by segment name leaked the same papyrus](#split-by-segment-id-leaks) | measuring tool | worked |
| 1.13 | [The sampler, not the network, smoothed the paint](#sampler-shrinks-painted-texture) | learned painter | worked in part |
| 1.14 | [A wider, warped retrain painted worse papyrus](#learned-painter-v5-failed) | learned painter | did not work |
| 1.15 | [No quick reader could measure what paint is worth](#real-ink-reader-too-weak-for-proxy) | teaching test | did not work |
| 1.16 | [What a strong reader needs to answer to ink](#what-public-reader-needs-to-answer) | what readers see | worked |
| 1.17 | [Readers learned the letter's place, not its ink](#readers-learned-letter-place-not-ink) | teaching test | test was faulty |
| 1.18 | [Paint-trained readers find real ink, slightly](#paint-only-readers-find-moved-real-ink) | teaching test | worked in part |
| 1.19 | [Does papyrus vary more around real letters](#brightness-spread-around-real-letters) | what ink does | not shown |
| 1.20 | [How many faint ink labels are not ink](#how-much-faint-label-is-not-ink) | what readers see | not shown |
| 1.21 | [What real ink changes under and inside strokes](#papyrus-under-and-inside-real-ink) | what ink does | not shown |
| 1.22 | [Guessing a reader's result from short training](#short-runs-as-reader-simulator) | measuring tool | worked in part |
| 1.23 | [Guessing how a reader would do, without training](#predicting-a-reader-without-training) | measuring tool | worked in part |
| 1.24 | [Painted strokes filled with grain from real ink](#real-grain-painter) | mixed ink | built, never tested |
| 1.25 | [Readers punish mixed papyrus detail](#mixed-papyrus-detail-is-punished) | what readers see | worked in part |
| 1.26 | [Painted letters added to scarce real ink](#painted-pairs-neither-help-nor-hurt) | teaching test | not shown |
| 1.27 | [Two meters for how real painted ink looks](#two-realism-meters) | measuring tool | worked in part |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="moved-real-ink-texture-painters"></a>

## 1.1 Cutting real ink texture onto other bare papyrus

*Mixed ink · 14 to 15 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether the leftover texture of real letters, cut out and put onto other bare papyrus, passes as real ink.

**What we did:** We subtracted the smooth background from real labelled letters and either added the remainder to a new spot or replaced the new spot's texture with it. Versions 0.0 to 0.7 of this painter changed depth projection, noise matching and the cutting operator. Each gated round was judged by a fresh small discriminator or a probe on a strong public ink reader (argus3), by the reader's response, and by stroke statistics.

**What came out:** Over five gated rounds no strength bin was credited. Only strong ink passed the first test once, at .587 [.45,.71] where .50 means indistinguishable, and that pass was later overturned by a control. The test of the reader's response failed in every round.

**Numbers:**

- Strong ink, real against synthetic, round 5 (0.5 = indistinguishable): **.587** [.45,.71]
- Bins credited after the control run on round 5: **none**
- Reader response lost when real ink is added rather than replacing the texture (target and source texture spread, grey levels): **37.6 vs 38.3**

**Told with it:** Small numbers of independent windows; the depth check was underpowered. Replacing texture brings the source papyrus along inside an 8 to 12 pixel band around the labels.

**Take away:** Adding a cut-out residual roughly doubles the papyrus noise, and replacing texture pastes another papyrus. Neither gave ink that our checks accepted.

**Later:** A control on 15 December showed that moved bare papyrus also scores as ink, so the round 5 strong pass was recorded as a fail.

**Programs:** [first_painters/cbank.py](programs/first_painters/cbank.py) (cuts real letter residuals into a bank of components); [first_painters/gen.py](programs/first_painters/gen.py) (plants bank residuals on other papyrus, several modes); [first_painters/r1.py](programs/first_painters/r1.py) (real-versus-synthetic discriminator test); [first_painters/r2.py](programs/first_painters/r2.py) (compares a strong reader's response to real and synthetic ink); [first_painters/r3.py](programs/first_painters/r3.py) (compares stroke statistics on a second scroll)

---

<a id="realism-judge-without-power"></a>

## 1.2 First realism judge could not see real ink

*Measuring tool · 14 December 2026 · test was faulty · void*

**We asked:** Can a small network trained to tell real ink from blank papyrus serve as the judge of painted ink?

**What we did:** Before judging painters, a freshly trained small network had to pass a positive control: tell real-ink crops from blank crops. The first round ran it beside three ways of moving real ink onto bare papyrus.

**What came out:** The control failed: AUC .38, .49 and .36 for faint, mid and strong (.5 is guessing), so no painter could be judged. Blank crops were 4.6 grey units brighter than real-ink crops, and with matched blanks the small network still stayed near .5.

**Numbers:**

- Positive control of the judge, faint / mid / strong (AUC): **.38 / .49 / .36** [.30,.47] [.39,.60] [.31,.67]
- Blank against real-ink brightness: **4.6 units**
- Same judge with brightness-matched blanks: **about .5**

**Told with it:** 28 to 30 units per strength class.

**Take away:** Run the real-against-blank control before any painter is judged, and draw blank crops from the same kind of papyrus.

**Later:** A strong public reader, probed on its own outputs, replaced this judge.

**Programs:** [first_painters/r1.py](programs/first_painters/r1.py) (first realism gate with its own judge); [first_painters/gen.py](programs/first_painters/gen.py) (moves real ink residuals onto bare papyrus)

---

<a id="faint-label-ink-on-neighbour-sheet"></a>

## 1.3 Claimed depth signs of faint ink did not hold

*What ink does · 14 to 15 December 2026 · did not work · withdrawn*

**We asked:** Where in depth does the signal cut out under faint ink labels sit, and do faint strokes shift or flatten the papyrus's depth profile?

**What we did:** The ink part of each labelled mark was cut out as the difference from a smoothed background. We looked at which layers it sat in, and a second pass tried to break two claimed effects: a local shift in depth and a flatter depth contrast under faint ink.

**What came out:** 247 of 587 faint pieces had their difference on the neighbouring sheet (layers 23 to 27), not on their own. No local depth shift held at any strength; shifts under 1.5 layers were not tested. The claim that faint ink's depth contrast is about 20 % flatter was an artefact of the ring shape.

**Numbers:**

- Faint pieces whose signal sits on the neighbouring sheet: **247 of 587**
- Claimed flatter depth contrast: **refuted (ring-shape artefact)**
- Local depth shift: **not found; 0 to 1.5 layers untested**

**Told with it:** Read from one estimate of the ink part; most of it is below the noise per mark.

**Take away:** Check which sheet a label's signal sits on, and test any ring-based effect with a same-shape null.

**Later:** The flatter-contrast and depth-shift claims were withdrawn the same night.

**Programs:** [first_painters/bleed_check.py](programs/first_painters/bleed_check.py) (finds which layers each cut-out piece sits in); [first_painters/cbank.py](programs/first_painters/cbank.py) (cuts ink pieces out of real windows); [first_painters/shift_fit.py](programs/first_painters/shift_fit.py) (fits a local depth shift under ink)

---

<a id="added-on-top-or-put-in-place"></a>

## 1.4 Real ink added on top, or put in the papyrus's place

*Mixed ink · 14 December 2026 · worked in part · first look*

**We asked:** When real ink is moved to other papyrus, should it be added to the papyrus there or take its place?

**What we did:** Real letters of three strengths were moved to bare papyrus in two ways: the ink's pattern added on top of the new papyrus, or the new papyrus replaced by the inked piece. Argus V3 read them, and we compared how much of the ink it found with the same letters in their own place.

**What came out:** Put in the papyrus's place, .18, .39 and .73 of the ink was found (faint, mid and strong letters), nearly as much as at home, .20, .44 and .75. Added on top it was only .11, .09 and .30.

**Numbers:**

- share of ink found in place: faint, mid, strong: **.20 / .44 / .75**
- added on top: **.11 / .09 / .30**
- put in the papyrus's place: **.18 / .39 / .73**

**Told with it:** Only nine pieces were strong. Putting a piece in place also pastes the papyrus it came on, and that gives ink away; a later test showed that moved bare papyrus looks like ink too.

**Take away:** Move ink as whole pieces, and always move bare pieces the same way beside them.

---

<a id="moved-blank-papyrus-reads-as-ink"></a>

## 1.5 Moving bare papyrus makes a strong reader see ink

*What readers see · 15 December 2026 · worked · counted twice*

**We asked:** We wanted to know whether a reader's response to transplanted ink comes from the ink or from the moving itself.

**What we did:** We planted texture cut from bare papyrus, with no ink in it, in letter-shaped outlines at new spots, exactly as our transplant painter plants ink. A probe on a strong public ink reader (argus3) then tried to tell these from untouched bare papyrus. The same patches put back in their own place were the control, and a second program with its own code repeated the run.

**What came out:** Moved bare patches were told from untouched papyrus at AUC .766, .680 and .707 (faint, mid, strong outlines; 0.5 is guessing). Planted real ink scored .795, .817 and .911, and real ink .719, .842 and .973. Put back in place, the bare patches scored about .44 and .37.

**Numbers:**

- Moved bare patch against untouched, faint outlines (AUC): **.766** [.703, .827]
- Moved bare patch against untouched, mid outlines (AUC): **.680** [.606, .751]
- Moved bare patch against untouched, strong outlines (AUC): **.707** [.627, .814]
- Independent repeat: moved bare patches, then zero-distance and untouched controls: **moved .660 / .682 / .748; controls .44 / .37 / .38**

**Told with it:** Seen with a probe on one reader's features; a simple linear observer on local patches did not see it. Ink the labelling model missed cannot be ruled out, and the strong bin has only 11 independent units in the repeat.

**Take away:** Any test of pasted or moved ink needs a control that moves bare papyrus the same way. Without it the reader may be answering to the move.

**Programs:** [first_painters/twin_bank.py](programs/first_painters/twin_bank.py) (builds bare-papyrus twins of planted components); [first_painters/twin_eval.py](programs/first_painters/twin_eval.py) (scores twins against untouched blanks with the probe); [first_painters/gen.py](programs/first_painters/gen.py) (the transplant painter used for both)

---

<a id="learned-inpainting-painter-v4"></a>

## 1.6 A learned painter that fills letters in papyrus

*Learned painter · 15 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether a small network can paint ink into a letter outline on the target's own papyrus and match real ink.

**What we did:** Two U-Net models on 17 depth layers were trained on public segments to fill the inside of a letter outline, given the surrounding papyrus, the outline and a strength. They were checked on held-out segments (812 letters, 54 segments) for blank painting, texture, ink strength in place and at a new spot, and copying. Version 4.1 kept the same weights and only changed the sampler.

**What came out:** It did not pass. In version 4.1 the texture was fixed (band power .955 to 1.002 of real), but the painted ink was weak: at a new spot .51 [.12,.76] of real strength for mid and .39 [.06,.68] for strong letters.

**Numbers:**

- Ink strength at a new spot, share of real, version 4.1: **mid .51, strong .39** mid [.12,.76], strong [.06,.68]
- Texture band power in place after the sampler change (1 = real): **.955-1.002**
- Held-out ground of the first check: **812 letters, 54 segments**

**Told with it:** The split between training and held-out data was made by segment name and may leak on PHerc 0500P2, where different segments cover the same papyrus. No reader was trained on this paint. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** A 32-step Euler sampler alone removed much of the fine texture; a 16-step midpoint sampler restored it. Weak ink was a separate fault.

**Later:** Version 5 replaced these weights with a retrain on a split cut by papyrus surface.

**Programs:** [first_painters/cgen.py](programs/first_painters/cgen.py) (conditional inpainting painter: pack, train, check); [first_painters/cgen4/check.py](programs/first_painters/cgen4/check.py) (runs the held-out checks); [first_painters/cgen4/ink_effect.py](programs/first_painters/cgen4/ink_effect.py) (measures painted ink strength against no-ink painting); [first_painters/cgen4/euler_shrink.py](programs/first_painters/cgen4/euler_shrink.py) (shows how the sampler shrinks contrast)

---

<a id="delta-painting-add-only-ink-change"></a>

## 1.7 Delta painting: add only the change ink makes

*Learned painter · 15 to 16 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether adding only the difference between a painting with ink and one without keeps the real papyrus untouched enough.

**What we did:** A retrained learned painter (version 5) painted each spot twice with the same noise, once with ink and once with strength zero. Only the difference was added to the real papyrus. The strength was set per model with a single dial, and the two models later passed a one-time check on new letters.

**What came out:** A detector told delta painting from untouched papyrus no better than with no ink (.540 vs .575 on training windows, .570 vs .585 unseen), where plain painting gave .902 and .761. The depth shape of one model was off by about 3 layers. Both painters passed all gating checks of the one-time read.

**Numbers:**

- Detector accuracy, delta painting against the same with no ink, and the old plain painting: **delta .540 / .570; no ink .575 / .585; old .902 / .761**
- Depth-shape distance of the second model (limit .63): **.88** [.71, 1.09]
- Painted ink level (90th percentile) on 0139 / 0814, painter 0 and painter 1: **p0 1.93 / 2.33, p1 1.10 / 1.06**

**Told with it:** The diagnosis numbers are screens on the painter's own windows, not a pass. The one-time check painted on each letter's own window, so it does not cover spots elsewhere.

**Take away:** Adding only the ink-minus-no-ink difference avoids the painter's own texture faults. It does not fix wrong strength or depth.

**Later:** Readers trained with this paint showed no gain yet in the first teaching test (see the record on the scarce teaching test).

**Programs:** [first_painters/cgen4/cg5.py](programs/first_painters/cgen4/cg5.py) (version 5 learned painter); [first_painters/cgen4/delta5.py](programs/first_painters/cgen4/delta5.py) (delta painting and its checks); [first_painters/cgen4/deltaw.py](programs/first_painters/cgen4/deltaw.py) (tests whether guidance changes only strength); [first_painters/proxy4/gate_v2.py](programs/first_painters/proxy4/gate_v2.py) (one-time check of the two painters)

---

<a id="first-teaching-test-painted-ink-scarce"></a>

## 1.8 Does painted ink help when real ink is scarce

*Teaching test · 15 to 16 December 2026 · not shown · counted once*

**We asked:** We wanted to know whether a reader trained on a quarter of the real ink plus delta-painted ink beats one trained on that quarter alone.

**What we did:** Small ink readers were trained from scratch in four arms: all real ink, a quarter of it, a quarter plus painted crops, and a quarter plus crops painted with no ink. Painted crops replaced real crops in each batch rather than being added. There were 48 runs, 12 whole seeds, read once.

**What came out:** No gain was seen yet: painted minus quarter-only was +.016 [-.016, +.043] and painted minus no-ink painting +.025 [-.004, +.050], in AUC units. All real against a quarter was +.088, so more real ink did help. A true gain of 2 points would print the same verdict 55 to 59 % of the time.

**Numbers:**

- Painted minus quarter of real ink (AUC): **+.016** [-.016, +.043]
- Chance that a true gain of 2 points prints the same verdict: **55-59 %**
- Power at a true gain of 3 and 5 points (simulated): **~35 % and ~90 %**

**Told with it:** Low power; painted crops replaced real ones; the no-ink painting also covered pixels labelled blank. A later small-sample rule widened the first difference to +1.6 [-4.0, +7.2] points.

**Take away:** Twelve seeds were too few to see a gain of a few points. A null here says little about painted ink.

**Later:** We later withdrew the reading that a gain of 5 points or more was unlikely.

**Programs:** [first_painters/proxy4/items3.py](programs/first_painters/proxy4/items3.py) (builds the letters and windows of the arms); [first_painters/proxy4/main4.py](programs/first_painters/proxy4/main4.py) (trains the arms); [first_painters/proxy4/paint4.py](programs/first_painters/proxy4/paint4.py) (paints the synthetic crops); [first_painters/proxy4/read4.py](programs/first_painters/proxy4/read4.py) (the one-time reading)

---

<a id="paint-tuned-until-a-reader-likes-it"></a>

## 1.9 Paint tuned until a strong reader likes it

*Calculated ink · 15 December 2026 · did not work · first look*

**We asked:** We wanted to know whether searching the settings of a training-free painter against a strong public reader (argus3) gives ink that passes as real.

**What we did:** A painter with about 50 settings edits only the target's own papyrus inside real letter outlines: band gains by depth, small depth shifts, generated texture and edge taper. An evolution search tuned it to the reader's scores on one half of the search data; the other half read it, with random-setting shams of the same change size.

**What came out:** The tuned paint fooled the reader (synthetic against blank .94, against real .55, where .5 is indistinguishable) but needed edits of about 34 grey levels rms. 111 texture statistics then told it from real ink at AUC .999. Random shams alone scored .41 to .67 against untouched blank.

**Numbers:**

- Tuned paint and real ink against blank, reader score (AUC): **.94 and .93**
- Texture statistics separating tuned paint from real (AUC): **.999**
- Size of edit needed, grey levels rms: **34**
- Four random shams of equal change size against blank (AUC): **.58, .41, .63, .67**

**Told with it:** These are search numbers on data used for tuning; no fresh split was read.

**Take away:** A painter optimised against one reader learns to fool that reader. Always judge with something the search never saw.

**Programs:** [tuned_paint/family2.py](programs/tuned_paint/family2.py) (the training-free painter and its settings); [tuned_paint/ceiling.py](programs/tuned_paint/ceiling.py) (searches settings against the reader, with shams); [tuned_paint/search2.py](programs/tuned_paint/search2.py) (joint search with texture and placement penalties); [tuned_paint/signature.py](programs/tuned_paint/signature.py) (the 111-number texture signature)

---

<a id="random-and-physics-brush-painters"></a>

## 1.10 Two calculated painters never tried on a reader

*Calculated ink · 15 December 2026 · built, never tested · first look*

**We asked:** We wanted two painters not tuned to any reader: a wide random range of physical changes, and a brush using real ink's measured brightening.

**What we did:** DR2b changes the target papyrus inside letter outlines with random effects over wide physical ranges. DR3 adds the measured mean depth profile of ink, a thin surface coat and a tiny lift, times a smooth pressure field. Each has a control with the same change size but no consistent direction.

**What came out:** Both passed a texture test of control against bare papyrus (bar .60; DR2b .56, .59, .53 for faint, mid, strong). The real-ink readers meant to score them failed first, so neither was ever tested for teaching. A warp for letter variety failed (.755 against a .60 bar).

**Numbers:**

- control against bare papyrus, texture test, middle strength (bar .60): **.587** [.53, .65]
- Warped against real letter outlines (bar .60): **.755**
- DR2 bug found by a mechanical check: draws that edited the whole crop: **9.9 %**
- Real-ink reader meant to score the families: **failed in all bins**

**Told with it:** Passing the control test means no visible artefact, not that the paint is like ink. Neither design was blind to the reader used earlier.

**Take away:** A range filled with 'physics' still needs a real-ink check. Check mechanically that edits stay near the letter.

**Programs:** [tuned_paint/drand2b.py](programs/tuned_paint/drand2b.py) (random-range painter DR2b and its control); [tuned_paint/brush.py](programs/tuned_paint/brush.py) (physics brush DR3 and its control); [tuned_paint/dr_indep_2b.py](programs/tuned_paint/dr_indep_2b.py) (texture test of DR2b)

---

<a id="painted-letter-placement-check"></a>

## 1.11 Do readers place painted letters correctly?

*Measuring tool · 15 December 2026 · worked in part · first look*

**We asked:** Does a strong public reader's map sit on a painted letter's outline as it sits on the same real letter?

**What we did:** Each moved letter was compared with its own real original under the same outline. A control, the real map moved by a few pixels, had to be told apart from the real one before the comparison counted.

**What came out:** A first read said strong painted letters failed on placement. With maps for all 240 windows the control was not readable (.778 and .732, bar .85), so the claim did not hold. A later paired version gave a passing control only for strong letters (win rate of painted against real .524 [.30,.65], .5 is no difference).

**Numbers:**

- First claim, 24 letters: **withdrawn**
- Control of the frozen unpaired check: **.778 / .732**
- Paired read, strong, painted against real: **win rate .524** [.30,.65]

**Told with it:** The check was revised four times; faint and mid stayed unreadable; it was never shown to see spill when the letter is in the right place.

**Take away:** A placement check needs its own control, and faint ink may give a reader map too weak to check at all.

**Programs:** [first_painters/place.py](programs/first_painters/place.py) (compares reader maps of painted and real letters); [first_painters/place_v5.py](programs/first_painters/place_v5.py) (frozen paired version with readability rule)

---

<a id="split-by-segment-id-leaks"></a>

## 1.12 Splitting by segment name leaked the same papyrus

*Measuring tool · 15 December 2026 · worked · counted once*

**We asked:** Are training and test windows separate when they are split by segment name?

**What we did:** We measured how much of each segment's 3D surface lies within 4 voxels of another's, and compared the two CT renders where they claim the same place.

**What came out:** PHerc 0500P2 segments often cover the same papyrus: 15 pairs across our two painter folds shared at least 5 % of their surface, the worst .98. Where two segments claim the same place their CT images correlate at a median of .63 (shuffled: 0). Splits were then cut by surface.

**Numbers:**

- Pairs across the two folds sharing 5 % or more: **15, worst .98**
- CT correlation at shared places: **median .63**

**Told with it:** Shares are per segment, not per window; the other two scrolls were first checked with a coarser method. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Cut train and test sets by the papyrus surface in 3D, never by segment name.

**Programs:** [tuned_paint/overlap_win.py](programs/tuned_paint/overlap_win.py) (measures shared surface window by window); [tuned_paint/overlap_verify.py](programs/tuned_paint/overlap_verify.py) (compares CT images at shared places)

---

<a id="sampler-shrinks-painted-texture"></a>

## 1.13 The sampler, not the network, smoothed the paint

*Learned painter · 15 December 2026 · worked in part · counted once*

**We asked:** Why did our diffusion-type painter lose about a tenth of the fine texture power of papyrus?

**What we did:** We computed what the 32-step Euler sampler does to the contrast of even a perfect model, then reran the same weights with a 16-step midpoint solver, which costs the same.

**What came out:** The Euler sampler alone shrinks contrast to .955-.961, a band power of .91-.92; we had measured .88-.90. With the midpoint solver the power was .955-1.002. Ink strength stayed too weak (new spot: mid .51, strong .39 of real).

**Numbers:**

- Contrast left by the sampler on a perfect model: **.955-.961**
- Band power with the midpoint solver: **.955-1.002**
- Ink strength at a new spot, share of real: **mid .51, strong .39** mid [.12,.76], strong [.06,.68]

**Told with it:** One painter design. A second calculation had said the sampler explained only half; the rerun showed it explained most. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Check what a sampler does to a perfect model before blaming the network for smooth output.

**Later:** The same day a correction of 'most' to 'about half' was itself withdrawn after the rerun.

**Programs:** [first_painters/cgen4/euler_shrink.py](programs/first_painters/cgen4/euler_shrink.py) (computes the sampler's shrinkage of a perfect model); [first_painters/cgen4/check_v41.py](programs/first_painters/cgen4/check_v41.py) (reruns the painter checks with the new solver)

---

<a id="learned-painter-v5-failed"></a>

## 1.14 A wider, warped retrain painted worse papyrus

*Learned painter · 15 December 2026 · did not work · counted once*

**We asked:** Does retraining the learned painter with a wider repainted area, a smooth-part loss and warped outlines give usable ink?

**What we did:** Two folds were trained on rented GPUs and read once on held-out letters and spots. Afterwards each suspect was tried on the painters' own windows: repainted width, sampler steps, earlier checkpoints.

**What came out:** It failed. Blank papyrus repainted without ink was told from untouched papyrus at AUC .960 [.946, .973] (.5 is guessing); fine texture was 10 to 15 % too strong. Ink in place was 1.66 of real [1.11, 2.03]. The halo width and earlier checkpoints did not explain it; the new training recipe did, part unknown.

**Numbers:**

- Blank repaint against untouched, 17 statistics (AUC): **.960** [.946,.973]
- Fine texture power, three finest bands: **1.098 / 1.145 / 1.125**
- Ink strength in place and at a new spot, share of real: **1.66 and 1.19** [1.11,2.03] [.67,1.70]
- Effect of the training recipe on detection: **+17 %** [13,21]

**Told with it:** Four things changed at once, so the cause is not known. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Change one thing per retrain, and repaint bare papyrus without ink as the control.

**Programs:** [first_painters/cgen4/train5.py](programs/first_painters/cgen4/train5.py) (trains the version 5 painter); [first_painters/cgen4/read_v5.py](programs/first_painters/cgen4/read_v5.py) (one-time read of the held-out checks); [first_painters/cgen4/diag5.py](programs/first_painters/cgen4/diag5.py) (tries each suspect on training windows)

---

<a id="real-ink-reader-too-weak-for-proxy"></a>

## 1.15 No quick reader could measure what paint is worth

*Teaching test · 15 to 16 December 2026 · did not work · counted once*

**We asked:** Can a reader trained on a few hundred real letters read ink on other papyrus well enough to serve as a yardstick for paint?

**What we did:** Three cheap readers were planned: a small network from scratch, a strong public reader briefly fine-tuned, and a linear layer on that reader's features. Each had to show real ink above a moved blank patch before any paint was tried.

**What came out:** The scratch network gained .027, .010 and .042 AUC over chance (faint, mid, strong); the bar was a lower end above .05. The linear layer gained nothing (-.003 to -.016). The scratch network did find moved blank patches, at AUC .89 to .94: the trace of cutting and moving is far easier to learn than ink.

**Numbers:**

- Scratch network, real ink over chance, faint / mid / strong: **+.027 / +.010 / +.042**
- Same network on moved blank patches (AUC): **.89-.94**
- Linear layer on a strong reader, gain over its start: **-.003 / -.003 / -.016**

**Told with it:** The fine-tuned reader's own failed read (-.192 to -.154) used labels turned wrongly and does not show that fine-tuning damages it. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Show the yardstick reads real ink before using it on paint; and never train on moved patches without matched moved blanks.

**Later:** On 22 December a label-turning fault was found in the fine-tuned reader's training; the linear reader's labels were right.

**Programs:** [first_painters/proxy/readers.py](programs/first_painters/proxy/readers.py) (the three quick readers); [first_painters/proxy_clean.py](programs/first_painters/proxy_clean.py) (clean read of the scratch reader); [first_painters/proxy_bc.py](programs/first_painters/proxy_bc.py) (fine-tune and linear readers)

---

<a id="what-public-reader-needs-to-answer"></a>

## 1.16 What a strong reader needs to answer to ink

*What readers see · 15 December 2026 · worked · first look*

**We asked:** Which changes to a real-ink crop make the strong public reader Argus V3 stop answering?

**What we did:** Twelve changes of the input were tried on real and blank crops: removing fine or coarse bands, flipping the depth order, scrambling the 2D arrangement, swapping the mean depth profile.

**What came out:** The answer survived a blur of 2 px and was near chance after 8 px. It died when the depth order was flipped (AUC .49 to .50) or the arrangement scrambled (.49 to .51). Swapping the mean depth profile did nothing.

**Numbers:**

- Depth flipped and arrangement scrambled (AUC): **.49-.50 and .49-.51**
- Blur: **survives 2 px, not 8 px**

**Told with it:** Crops of segments the reader was trained on.

**Take away:** Matching brightness by depth is not enough; the arrangement in the plane and the order in depth must be right.

**Programs:** [tuned_paint/diag0.py](programs/tuned_paint/diag0.py) (input ablations on real and blank crops)

---

<a id="readers-learned-letter-place-not-ink"></a>

## 1.17 Readers learned the letter's place, not its ink

*Teaching test · 16 December 2026 · test was faulty · counted once*

**We asked:** We wanted to know why readers trained only on paint failed, and whether they can learn the paint once that cause is removed.

**What we did:** An audit of the first painter screen found that the training cutter always centred ink crops on the ink, so position alone predicted the labels. We wrote a new cutter that does not centre, and reran a learnability gate with seven seeds per arm on 320 crops.

**What came out:** Position alone read painted crops at AUC .84 and .80 and real ones at .73 and .72; with the new cutter it read .50 to .53. In the new gate every painted arm was still too hard to learn: gain on held-out paint .017 to .043 AUC, under the bar of .05.

**Numbers:**

- AUC of position alone on painted and real crops (0.5 = guessing): **.84 / .80 painted, .73 / .72 real**
- Position alone with the new cutter: **.50-.53**
- Gain on held-out paint, strongest arm of the new gate (AUC, bar .05): **+.043** [+.030, +.056]

**Told with it:** The first painter screen says nothing about whether the paint can teach. The new gate used small 2D readers on painted crops only, not real ink.

**Take away:** Never centre training crops on the label. Check what position alone scores before trusting any reader result.

**Later:** On 17 December a 3D reader did learn the paint on both scrolls (gain +.093 on 0814, +.363 on 0139 at a higher strength).

**Programs:** [first_painters/proxy4/next/where_ink.py](programs/first_painters/proxy4/next/where_ink.py) (scores position alone on training crops); [first_painters/proxy4/next/cross_read.py](programs/first_painters/proxy4/next/cross_read.py) (the audit of the painter screen); [first_painters/proxy4/next/cutter.py](programs/first_painters/proxy4/next/cutter.py) (crop cutter that does not centre on ink); [first_painters/proxy4/next/gate4.py](programs/first_painters/proxy4/next/gate4.py) (learnability gate)

---

<a id="paint-only-readers-find-moved-real-ink"></a>

## 1.18 Paint-trained readers find real ink, slightly

*Teaching test · 17 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether 3D readers trained only on our painted ink respond to real ink of PHerc 0814.

**What we did:** Twelve 3D readers trained only on paint scored 1,078 real letter patches moved away from their place against bare patches of the same window. After the one reading, a control compared each letter patch with bare papyrus of the same outline right beside it.

**What came out:** The readers preferred the real letter patch to a distant bare patch by +.051 [+.019, +.083] above guessing (0). Against bare papyrus right beside the letter the gain was +.021 [+.005, +.037] on 876 letters, less than half.

**Numbers:**

- Preference for the real letter patch over a bare patch (0 = guessing): **+.051** [+.019, +.083]
- Same, against bare papyrus right beside the letter: **+.021** [+.005, +.037]
- Strong letters only, which point the other way: **-.086 (16 letters)** [-.257, +.085]
- Gain on letters brighter than the bare patch and on the others: **+.122 and -.024** [+.090, +.154] and [-.056, +.008]

**Told with it:** The paint's strength and depth were tuned with real 0814 ink, on 21 of the exam places. The question was changed before the paint was scored, the result rests on faint letters and brightness, and this is one scroll of public tuning data.

**Take away:** Paint-only training gave a small but real response to real faint ink. It is far from reading, and part of it follows brightness.

**Later:** The control beside the letter showed that only +.021 of the +.051 stays with the letter itself.

**Programs:** [first_painters/proxy4/next/proof3d.py](programs/first_painters/proxy4/next/proof3d.py) (scores moved real letters with paint-trained readers); [first_painters/proxy4/next/near3d.py](programs/first_painters/proxy4/next/near3d.py) (control against bare papyrus beside the letter); [first_painters/proxy4/next/learn3d.py](programs/first_painters/proxy4/next/learn3d.py) (trains the 3D readers on paint)

---

<a id="brightness-spread-around-real-letters"></a>

## 1.19 Does papyrus vary more around real letters

*What ink does · 17 December 2026 · not shown · counted once*

**We asked:** We wanted to know whether the ring of papyrus just outside a real letter varies more than around bare or painted outlines.

**What we did:** We measured the spread 2 to 8 pixels outside letters on the training halves and compared it with bare outlines, first freely placed, then through exactly the same ring mask. Today's paint was compared with real letters through one mask.

**What came out:** The first, unmatched comparison showed more spread at real letters, but it measured bare papyrus through about 3 times more ring pixels. Through the same mask the differences were +.021, -.016 and +.033, all including 0. Against today's paint, one of three cells showed real letters varying more (+.074 [+.012, +.162]), half of it from one letter.

**Numbers:**

- Extra ring pixels in the unmatched control: **about 3x**
- Real minus bare through the same ring mask, first cell: **+.021** [−.011, +.055]
- Real letters minus today's paint, the one cell with a word: **+.074** [+.012, +.162]

**Told with it:** The matched-mask comparison was added after the first result. Training halves of two public scrolls only.

**Take away:** Compare real and painted surroundings through the same pixel mask. An unmatched mask size can create a difference by itself.

**Programs:** [halo/halo_ctrl.py](programs/halo/halo_ctrl.py) (ring-spread comparison with bare outlines); [halo/today_mm.py](programs/halo/today_mm.py) (paint against real through one mask); [halo/maskx.py](programs/halo/maskx.py) (same-mask control)

---

<a id="how-much-faint-label-is-not-ink"></a>

## 1.20 How many faint ink labels are not ink

*What readers see · 17 December 2026 · not shown · counted once*

**We asked:** We wanted to know what share of the letters a teacher model calls faint ink is really bare papyrus.

**What we did:** Without reading any reader's opinion, we bounded the share from where faint letters sit relative to stronger ones (text lines) and from the CT under them, on PHerc 0814, with 0139 as comparison. The bounds were pre-registered and tested in simulation.

**What came out:** The share is not identified: for 0814 the 95 % upper bounds are .99 to 1.00, so anything from none to all of the faint labels could be papyrus. The CT alone barely tells faint letters from bare (AUC .49 to .57, 0.5 is guessing).

**Numbers:**

- Upper bound on the non-ink share of faint letters, 0814, first half: **<= .99**
- CT alone on 0814 faint letters (AUC): **.49-.57**
- Upper bound on 0139, the half with 50 faint letters: **<= .81**

**Told with it:** The upper bounds assume that false labels are not placed by the writing, which may not hold near text. A replay by a second program was still pending when the page was written.

**Take away:** Faint labels on 0814 should not be treated as verified ink. A painter or reader judged against them may be judged against a mix.

**Programs:** [purity/feat.py](programs/purity/feat.py) (features per letter and placement); [purity/sim.py](programs/purity/sim.py) (simulation check of the bounds); [purity/real.py](programs/purity/real.py) (the real-data reading); [purity/a2_step1.py](programs/purity/a2_step1.py) (second attempt with narrower bands)

---

<a id="papyrus-under-and-inside-real-ink"></a>

## 1.21 What real ink changes under and inside strokes

*What ink does · 17 to 18 December 2026 · not shown · counted once*

**We asked:** We wanted to know whether real ink changes the papyrus under or inside a stroke in ways a paint would have to copy.

**What we did:** Four measurements without any reader, on up to 848 letters in 66 places, each against nearby bare sites with a bare-against-bare placebo. They covered density under the ink, surface height, fibre directionality and the brightness of the ring around letters. Separately, eight properties of the stroke core on 86 letters of PHerc 0814 (31 places) were compared between real ink and our paint of that day.

**What came out:** No dent, raise or ink-specific density change was shown (density beyond ±3 % excluded; added directionality above +1.7 % excluded). Letters sit on papyrus about 2 % brighter than the nearby bare sites (+.0235 [+.0056, +.0416]), cause unknown. The ink layers themselves are brighter by grey +5.2 to +7.9. In the stroke core all eight properties showed no gap between real ink and paint, but in level that test could not tell the paint from no paint or from twice the paint.

**Numbers:**

- Density under the ink, letter minus bare (log mean CT): **+.0168** [−.0018, +.0367]
- Surface dent or raise, layers: **+.18** [−.05, +.41]
- Ring brightness where letters sit: **+.0235** [+.0056, +.0416]
- Ink brightening by layer, letter over bare, layers s+0 to s+4: **1.043 to 1.129**
- Excluded gap sizes (bare-core standard deviations): **0.12 to 0.53**
- Paint's whole core-mean effect, not excludable: **+0.070 (0.11 sd)**

**Told with it:** The brighter-papyrus finding is marginal and all from PHerc 0139. Letters with thin cores were dropped, and no shift in height could not be established either. The stroke-core test was too small to exclude a gap, and its outlines were chosen by the teacher model.

**Take away:** For painting, the measured change is a brightening of a few grey levels in a few layers. Nothing here supports painting dents, density below the surface or fibre texture.

**Programs:** [under_ink/under.py](programs/under_ink/under.py) (the four CT measurements, one run); [strength_scale/core/core_props.py](programs/strength_scale/core/core_props.py) (computes the eight stroke-core properties)

---

<a id="short-runs-as-reader-simulator"></a>

## 1.22 Guessing a reader's result from short training

*Measuring tool · 17 December 2026 · worked in part · first look*

**We asked:** We wanted to drop bad paint versions in minutes instead of training readers for the full length.

**What we did:** A small 2D reader was trained for 1,200 of 19,200 steps (about 3 minutes a version) on 15 paint conditions already read at full length, under a pass rule filed before. A second predictor used only two signal statistics with no training.

**What came out:** The short runs dropped no better version wrongly (0 of 13), made 0 order errors in 69 clear pairs and had rank correlation +.90 [+.61, +.99]. They matched the full-run word in 11 of 15 cases, so the verdict was: safe order but weak fit, report only.

**Numbers:**

- Rank correlation of short runs with full runs: **+0.902** [+0.61, +0.99]
- Wrong drops of better versions: **0 of 13**
- Full-run words matched (a constant guess would match 12 of 15): **11 of 15**
- Cost per version: **2.7 min**

**Told with it:** The page was written automatically and not yet reviewed. Calibrated for a 2D reader on strength, blanks, mixing and edges, not on painter texture, and part of the pass rule was amended after some short runs had been seen.

**Take away:** Short training runs can order paint strengths cheaply. Do not use them to call a version learnable.

**Programs:** [simulator/sim2d.py](programs/simulator/sim2d.py) (short training runs); [simulator/analyze.py](programs/simulator/analyze.py) (applies the filed pass rule); [simulator/c4fit.py](programs/simulator/c4fit.py) (the no-training predictor)

---

<a id="predicting-a-reader-without-training"></a>

## 1.23 Guessing how a reader would do, without training

*Measuring tool · 17 December 2026 · worked in part · counted once*

**We asked:** Can we know in minutes, without training a reader, how well it would learn from a given paint?

**What we did:** A linear 'ideal observer' on 102 simple features of the very training crops was fitted on some places of PHerc 0139 and 0814 and read on others, with and without paint. Its ranking was compared with 12 past full trainings. Then it predicted a 3D reader's result before that result existed. Untrained random networks were tried beside it.

**What came out:** It got the order of past 2D runs right (rank correlation +.925, where 0 is chance) but not the level. The blind 3D prediction was far too low: +.007 to +.010 predicted on 0814 against +.093 read, and +.051 to +.076 on 0139 against +.363 (gain in AUC over the same crop without paint; 0 is nothing).

**Numbers:**

- rank agreement with 12 past 2D trainings: **+.925** [+.66, +1.00]
- PHerc 0814 weak paint, 3D reader: gain read (the prediction was +.007 to +.010): **+.093** [+.078, +.108]
- PHerc 0139 strong paint, 3D reader: predicted, then read: **+.076 / +.051 predicted; +.363 read** [+.330, +.396]
- time for a first answer: **about 15-25 min**

**Told with it:** A second program's replay was still open. A rule that looks only at paint strength earned the same verdict, so the tool adds little beyond strength except for mixes. It is blind to changes of pattern that keep the averages.

**Take away:** A cheap straight-line measure of the crops can rank paint strengths, but cannot say what a different reader or training recipe will make of them. Test such a predictor blind and set a strength-only baseline beside it.

**Programs:** [simulator2/observer.py](programs/simulator2/observer.py) (linear ideal observer on the training crops); [simulator2/crops.py](programs/simulator2/crops.py) (makes the crop bank with the same painter); [simulator2/probe.py](programs/simulator2/probe.py) (untrained random networks as feature maps); [simulator2/p2sim.py](programs/simulator2/p2sim.py) (blind prediction for a new paint version); [simulator2/judge2.py](programs/simulator2/judge2.py) (judges the predictor against past trainings); [simulator2/baseline_strength.py](programs/simulator2/baseline_strength.py) (the strength-only baseline)

---

<a id="real-grain-painter"></a>

## 1.24 Painted strokes filled with grain from real ink

*Mixed ink · 17 December 2026 · built, never tested · first look*

**We asked:** We wanted to know whether giving painted strokes the fine grain cut from real letters would help a reader.

**What we did:** Inside each painted stroke and its rim, fine grain cut from real letters of the same scroll in the training half was laid on top of our paint, keeping the overall strength. A matching control lays grain cut from bare papyrus twins with no stroke paint. A second program rebuilt the banks byte for byte.

**What came out:** The painter passed its own checks and was handed over, but no reader was ever run with it. The finest pattern inside strokes, relative to the bare papyrus around, was already about equal: real 0.96 to 1.00, old paint 0.99 to 1.05, this paint 1.03 to 1.08.

**Numbers:**

- Fine pattern in stroke core relative to surroundings: real, old paint, grain paint: **0.96-1.00, 0.99-1.05, 1.03-1.08**
- Cost per letter against the earlier painter: **3.4-4.9x**
- Reader runs: **none**

**Told with it:** No result on any reader. Donor letters may carry their own papyrus, which the bare-grain control was built to catch.

**Take away:** Measure the gap before closing it: the pattern's size already matched, so this changes only where the grain comes from.

**Later:** It was moved off PHerc 0814 the same day and planned as a first version for a later test bench.

**Programs:** [real_grain/p2grain.py](programs/real_grain/p2grain.py) (the real-grain painter); [real_grain/p2cue.py](programs/real_grain/p2cue.py) (the bare-grain control); [real_grain/selfcheck_p2.py](programs/real_grain/selfcheck_p2.py) (checks of the painter)

---

<a id="mixed-papyrus-detail-is-punished"></a>

## 1.25 Readers punish mixed papyrus detail

*What readers see · 17 December 2026 · worked in part · first look*

**We asked:** When one size of detail is swapped between two papyrus spots, how do frozen readers of real ink react?

**What we did:** For faint PHerc 0814 letters, fine, middle or coarse detail was swapped between the letter and a bare spot, and whole bare patches were moved as a control.

**What came out:** Moving a whole bare patch was harmless (-.003 [-.037, +.027]). Swapping only the fine or middle band took the score well below bare papyrus (.37 and .41 against .50).

**Numbers:**

- whole bare patch moved: **-.003** [-.037, +.027]
- score after swapping one band (bare = .50): **FINE .37, MIDDLE .41**

**Told with it:** An observation made after the fact that decides nothing; faint letters, four readers. No property of ink was shown as needed.

**Take away:** A painter that adds its own texture to a host makes a mixture readers may reject; move whole patches.

**Programs:** [strength_scale/ingredient/ingredient.py](programs/strength_scale/ingredient/ingredient.py) (builds the band swaps); [strength_scale/ingredient/read_ingredient.py](programs/strength_scale/ingredient/read_ingredient.py) (the reading)

---

<a id="painted-pairs-neither-help-nor-hurt"></a>

## 1.26 Painted letters added to scarce real ink

*Teaching test · 18 to 19 December 2026 · not shown · counted once*

**We asked:** We wanted to know whether painted letter pairs from our third fixed painter help, or hurt, a reader that has only a quarter of the real ink.

**What we did:** 3D readers trained with a quarter of the real ink were compared with the same readers where 4 bare crops per batch were replaced by painted swap pairs (painter FE3: calculated ink with a measured edge and depth and with neighbouring letters as context). The score is how much the reader prefers a real letter to bare papyrus right beside it, on 1,251 letters of PHerc 0139 in 78 places.

**What came out:** Painted minus not painted was -.0005 [-.0163, +.0154]: no difference shown. The paint is safe to train with by the filed margin of .02, but it is not shown to replace any real ink.

**Numbers:**

- Reader with painted pairs minus reader without (0 = no difference): **-0.0005** [-0.0163, +0.0154]
- The reader without paint on one half, showing the test can see ink: **+0.0570** [+0.0404, +0.0724]
- Public scroll no reader trained on (0500P2): **+0.0099** [-0.0197, +0.0396]

**Told with it:** Half of the places had already been read for the same contrast, and the paint's design used test windows of the other half. The training was not exactly repeatable on the rented machines. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** 'Not worse' is not 'helps'. Say separately what a paint may be trained with and what it can stand in for.

**Programs:** [first_painters/proxy4/next/train3arms15.py](programs/first_painters/proxy4/next/train3arms15.py) (painter FE3 inside the training loop); [first_painters/proxy4/next/train3mix.py](programs/first_painters/proxy4/next/train3mix.py) (mixes real and painted crops); [first_painters/proxy4/next/read_cpu4.py](programs/first_painters/proxy4/next/read_cpu4.py) (scores all weights and reads the result)

---

<a id="two-realism-meters"></a>

## 1.27 Two meters for how real painted ink looks

*Measuring tool · 18 December 2026 · worked in part · counted once*

**We asked:** We wanted a meter that says whether a paint closes the gap between real faint ink and bare papyrus.

**What we did:** The first meter is a logistic on 24 simple CT features that picks which of two sites is real ink, held out by place (751 letters, 66 places). The second is a small paired convolutional network on the same letters. Both have floors made from bare against bare sites, and a gate that must pass before any paint is judged.

**What came out:** The first meter passed its gate narrowly: real ink was told from bare papyrus at .613 [.575, .654] (50 % is guessing). Two smooth paints read .904 and .921, much easier to spot than no paint; no paint form was shown to close the gap. The network's gate failed (.593, not above its ring floor), so it gives no words.

**Numbers:**

- Logistic meter: real ink against bare papyrus (accuracy): **.613** [.575, .654]
- Smooth additive paint against real (accuracy): **.904** [.871, .935]
- Network meter: no paint above the ring floor: **+.047** [−.010, +.107]
- Real ink's brightening just outside the labelled outline (log, 0-2 px): **+.060** [+.020, +.106]

**Told with it:** The logistic meter is far more sensitive to a paint's errors than to its successes, and one of its two letter halves fails the gate alone. The network trained on only about 63 % of the letters per fold.

**Take away:** Test a realism meter on bare-against-bare sites first, and check its power at the real effect size. Painting only inside the label misses ink that extends past it.

**Programs:** [realism/realism.py](programs/realism/realism.py) (24-feature logistic meter); [realism/realism2.py](programs/realism/realism2.py) (paired CNN meter); [realism/paircritic.py](programs/realism/paircritic.py) (reusable paired critic network)
