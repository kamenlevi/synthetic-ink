# 2. The hunt for differences

17 to 21 December 2026. Painted ink and real ink were held side by side: brightness, depth, texture, edges, and what a reader answers to each.

| | Test | Kind | Outcome |
|---|---|---|---|
| 2.1 | [Crooked labels spoiled lessons for a strong reader](#strong-reader-taught-with-moved-blanks) | teaching test | test was faulty |
| 2.2 | [Teaching fake papyrus as "no ink"](#fake-papyrus-as-not-ink) | teaching test | worked in part |
| 2.3 | [Hunting differences between paint and real ink](#painter-difference-hunt-dials) | measuring tool | worked in part |
| 2.4 | [Why painted crops held half as much ink](#painted-crops-half-the-ink) | measuring tool | worked |
| 2.5 | [Real-ink readers see the paint at an eighth](#paint-as-seen-by-frozen-readers) | what readers see | worked in part |
| 2.6 | [Widening paint's strength spread, then parking it](#strength-spread-fix) | calculated ink | worked in part |
| 2.7 | [Choosing papyrus more like the letter's own](#choosing-host-papyrus) | measuring tool | did not work |
| 2.8 | [Real ink and the papyrus pattern at depth](#real-ink-papyrus-pattern-at-depth) | what ink does | not shown |
| 2.9 | [A critic that could not see ink either](#critic-cannot-tell-bare-from-real) | measuring tool | test was faulty |
| 2.10 | [Weak paint is not learned; strong paint is](#strength-decides-if-paint-is-learned) | teaching test | worked in part |
| 2.11 | [A test bench for whether painted ink teaches](#bench-reproduces-painted-ink-teaching) | teaching test | worked |
| 2.12 | [Swapping two letters stops readers remembering places](#letter-swap-removes-place-memory) | teaching test | worked |
| 2.13 | [Why paint is learned on one scroll, not another](#why-one-scroll-is-harder) | teaching test | not shown |
| 2.14 | [A reader with a 3D front learns faint paint](#3d-reader-learns-the-paint) | teaching test | worked |
| 2.15 | [Paint-taught readers follow brightness](#cue-and-brightness-in-paint-readers) | what readers see | worked |
| 2.16 | [No mark of faint real ink in stroke cores](#real-ink-core-against-paint) | what ink does | not shown |
| 2.17 | [Faint ink's strength scale reads zero on one scroll](#ink-strength-scale-across-scrolls) | measuring tool | worked in part |
| 2.18 | [No property of faint ink shown to be needed](#property-readers-rely-on) | what readers see | not shown |
| 2.19 | [Moved letters do not stand for untouched ones](#moved-letters-do-not-stand-for-untouched-ones) | what readers see | worked in part |
| 2.20 | [What readers see: moved real letters versus painted](#readers-moved-real-vs-painted-letters) | what readers see | test was faulty |
| 2.21 | [Does real faint ink change fine papyrus texture?](#real-faint-ink-fine-texture) | what ink does | worked in part |
| 2.22 | [Readers: smooth texture and a brightness layer](#smooth-ink-layer-and-texture-on-readers) | what readers see | worked in part |
| 2.23 | [Painting real ink's measured brightness and texture profile](#measured-profile-paint-mr-gates) | calculated ink | worked in part |
| 2.24 | [Does ink that follows surface bumps look realer?](#paint-following-surface-bumps) | calculated ink | did not work |
| 2.25 | [Basic checks of painted training letters against real](#painted-training-letters-versus-real-basics) | measuring tool | worked |
| 2.26 | [Where real faint ink sits in depth](#depth-of-real-ink-and-surface-estimate) | what ink does | not shown |
| 2.27 | [Is real faint ink smoother than its brightness?](#texture-profile-by-depth-gapfill) | what ink does | worked in part |
| 2.28 | [A first judge for paint failed its controls](#first-paint-judge-gave-no-word) | measuring tool | test was faulty |
| 2.29 | [Which faint real letters do readers see?](#which-letters-do-readers-see) | what readers see | not shown |
| 2.30 | [Do a letter's surroundings decide if it's seen?](#surroundings-of-seen-letters) | what readers see | not shown |
| 2.31 | [Does the paint change what readers are sensitive to?](#does-paint-sit-where-readers-look) | measuring tool | worked in part |
| 2.32 | [Moving ink as a difference from smooth papyrus](#moving-the-difference-failed-by-construction) | mixed ink | did not work |
| 2.33 | [Painter version FE3 against real ink, by readers](#readers-score-painter-as-share-of-real) | what readers see | worked in part |
| 2.34 | [Which property of real ink do readers use?](#which-ink-property-readers-use) | what readers see | not shown |
| 2.35 | [The real-ink yardstick failed its own placebo](#real-ink-reference-fails-placebo) | measuring tool | did not work |
| 2.36 | [A difference table for painter version FE3](#difference-table-painter-fe3) | measuring tool | worked in part |
| 2.37 | [Can paint settings carry to unseen papyrus?](#paint-target-rule-across-places) | calculated ink | did not work |
| 2.38 | [Our real-ink depth targets were inflated by selection](#surface-pick-bias-in-real-targets) | measuring tool | worked |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="strong-reader-taught-with-moved-blanks"></a>

## 2.1 Crooked labels spoiled lessons for a strong reader

*Teaching test · 8 to 22 December 2026 · test was faulty · withdrawn*

**We asked:** Were the failed attempts to teach the strong public reader Argus V3 further, on real and moved crops, a fair test?

**What we did:** We read the code and result files of each attempt. In one, crops with real letters and with moved bare blanks were turned first and the label moved afterwards. In others the public labels themselves lay beside the ink.

**What came out:** In that attempt the labels were right in 2 of 8 views and 17 to 24 px off in the rest, so its damage to Argus V3 is weakened as evidence. Whether straight labels help Argus V3 is untested.

**Numbers:**

- label position after turning then moving: **right in 2 of 8 views, 17 to 24 px off in 6**
- state of the question: **untested**

**Told with it:** That the wrong places caused the falls is a guess; the learning rate and tiny batches are other reasons.

**Take away:** When moving or turning crops, move the labels first and check all eight views on a made-up shape.

**Programs:** [history/turn_then_move.py](programs/history/turn_then_move.py) (made-up shape showing the label error)

---

<a id="fake-papyrus-as-not-ink"></a>

## 2.2 Teaching fake papyrus as "no ink"

*Teaching test · 14 to 18 December 2026 · worked in part · first look*

**We asked:** Does a reader get safer if it is shown fake or damaged papyrus and told that this is not ink?

**What we did:** We looked at four tries, by others and by us: twins with their layers reversed, pieces with air, noise, shuffled and inverted papyrus, and flat bumps beside paint.

**What came out:** Reversed twins cured marks on reversed papyrus: a public reader's false marks there fell from 7.25 to .38 %. Pieces with air, noise, shuffled and inverted papyrus made a reader worse and no safer against fakes. Flat bumps beside paint showed no difference.

**Numbers:**

- false marks on reversed papyrus, public reader, before and after: **7.25 to .38**

**Told with it:** Report only. Its makers say that the reversed twins can cost faint strokes; we didn't measure that. Bends, steps and drawn cracks were never tried.

**Take away:** Make fakes only from papyrus that is surely bare, and check that faint strokes survive the lesson.

---

<a id="painter-difference-hunt-dials"></a>

## 2.3 Hunting differences between paint and real ink

*Measuring tool · 16 December 2026 · worked in part · first look*

**We asked:** Which numbers differ between painted and real letters in both painters and both scrolls?

**What we did:** About thirty measures of depth, texture and halo were computed on matched letters, for two learned painters, with and without our strength and depth settings, on real ink, paint and blank papyrus.

**What came out:** Only 2 of 29 lines differed the same way in both painters and both scrolls: ink pixels per crop (19.5 against 23.7 %) and how neighbouring layers move together. A depth error on 0139 came from our own setting, not the painter. Three earlier differences were dropped.

**Numbers:**

- Lines that repeat in both painters and scrolls: **2 of 29**
- Source of the depth error: **our setting**

**Told with it:** Tuning ground, not a result. Most measures are noisy next to papyrus.

**Take away:** Measure the raw painter beside the adjusted one, or your own settings show up as the painter's faults.

**Later:** Painter version 2 was then found to make its ink one flat value per layer; the texture lines were withdrawn as ink faults.

**Programs:** [first_painters/proxy4/next/diag_ct.py](programs/first_painters/proxy4/next/diag_ct.py) (first round of difference measures); [first_painters/proxy4/next/diag_ct2.py](programs/first_painters/proxy4/next/diag_ct2.py) (second round, raw and adjusted paint); [first_painters/proxy4/next/dials.py](programs/first_painters/proxy4/next/dials.py) (sets strength, depth and halo of each letter)

---

<a id="painted-crops-half-the-ink"></a>

## 2.4 Why painted crops held half as much ink

*Measuring tool · 16 December 2026 · worked · first look*

**We asked:** Why does a painted training crop hold about half as many ink pixels as a real one?

**What we did:** We counted, by letter size, which real letters ever got painted and how much of each letter's pixels a painted crop showed.

**What came out:** Weighted as training draws them, only 54 % of the letters' pixels were ever painted. Ink share was .390 in real crops; small letters were drawn too often and large ones only in thin views.

**Numbers:**

- Letter pixels that get painted: **0.54**
- Ink share of a real crop, all letters: **0.390**

**Told with it:** One cell of the training set; counted from labels only.

**Take away:** Compare the ink share of painted and real crops before training on them.

**Programs:** [first_painters/proxy4/next/layout_size.py](programs/first_painters/proxy4/next/layout_size.py) (counts painted pixels by letter size); [first_painters/proxy4/next/layout_weights.py](programs/first_painters/proxy4/next/layout_weights.py) (weighs letters as training draws them)

---

<a id="paint-as-seen-by-frozen-readers"></a>

## 2.5 Real-ink readers see the paint at an eighth

*What readers see · 16 to 17 December 2026 · worked in part · first look*

**We asked:** Do readers trained only on real ink answer to our paint, and does giving the paint one property of real ink help?

**What we did:** Twelve small readers scored real letters, painted ones and controls on the same letters, with the paint also matched to real ink's strength. A second round swapped one part at a time (a texture band, the edge, the core, the halo, depth layers) between real and painted letters.

**What came out:** Over bare papyrus real letters scored +.132 [.095, .168] and painted ones +.016 [.012, .020]: an eighth (.12 [.08, .18]). In the swap round no texture band, edge or halo was shown to matter; only the core of the stroke was named (+.044 [.009, .074]). Real letters moved to bare papyrus beat today's paint by +.043 [.001, .081].

**Numbers:**

- Real and painted letters over bare papyrus (AUC): **+.132 and +.016**
- Paint as a share of real: **0.12** [.08,.18]
- Gain of today's paint from the real stroke core: **+.044** [.009,.074]
- Moved real letter beyond today's paint: **+.043**

**Told with it:** Tuning ground, report only; one named part out of many tried is a lead, not a finding.

**Take away:** Ask a frozen real-ink reader whether it sees the paint at all before spending money on training with it.

**Programs:** [first_painters/proxy4/next/glass33.py](programs/first_painters/proxy4/next/glass33.py) (frozen readers on real, painted and control letters); [first_painters/proxy4/next/glass2.py](programs/first_painters/proxy4/next/glass2.py) (swaps one part between real and painted letters); [first_painters/proxy4/next/twin33.py](programs/first_painters/proxy4/next/twin33.py) (builds the matched letter set)

---

<a id="strength-spread-fix"></a>

## 2.6 Widening paint's strength spread, then parking it

*Calculated ink · 16 December 2026 · worked in part · first look*

**We asked:** Real letters differ a lot in strength; does giving each painted letter its own spread close that gap?

**What we did:** A strength factor was drawn per letter with a spread of half the mean or, after tuning, more. The painted minus real difference in spread was checked on matched letters, with bare papyrus as control, then a stricter rule asking the faintest letters not to get too faint.

**What came out:** The first look passed: the spread gap went from -.116 to -.044 [-.113, +.052] (0 is real). On the stricter rule the fix failed, the faintest letters coming out too faint, and it was parked. Painter version 2 stayed.

**Numbers:**

- Difference in strength spread, painted minus real, before and after: **-.116 to -.044**
- Stricter rule on the tuning half: **failed**

**Told with it:** Tuning ground. The fix was never tried in training.

**Take away:** A spread can be matched on average while the weakest letters end up fainter than any real one.

**Later:** Parked until a later gate was read; not disproved.

**Programs:** [first_painters/proxy4/next/v3_strength.py](programs/first_painters/proxy4/next/v3_strength.py) (draws a strength per painted letter); [first_painters/proxy4/next/merge3.py](programs/first_painters/proxy4/next/merge3.py) (paired change on the same matched spots)

---

<a id="choosing-host-papyrus"></a>

## 2.7 Choosing papyrus more like the letter's own

*Measuring tool · 16 to 17 December 2026 · did not work · counted once*

**We asked:** Is paint judged different from real ink because we paint it on papyrus unlike the papyrus real letters sit on?

**What we did:** Bare spots were chosen to match the papyrus right beside each letter. The rule was fixed on one half and looked at once on the other.

**What came out:** It did not pass. A first rule made spots too alike and was withdrawn. The second moved some texture measures towards real and others away: skew of grey values went from +.032 to +.078 [.033, .116] from real. Differences in layer make-up stayed whichever spot was chosen.

**Numbers:**

- Skew difference, bare minus real, usual spot then matched spot: **+.032 to +.078**
- Verdict of the one look: **no pass**
- Differences that no spot choice removes: **skew, layers, depth thickness**

**Told with it:** Tuning ground, one look.

**Take away:** The remaining differences sit at the ink's own depth, not in the choice of papyrus.

**Programs:** [first_painters/proxy4/next/host3.py](programs/first_painters/proxy4/next/host3.py) (picks bare spots matching the letter's surroundings); [first_painters/proxy4/next/depth_test.py](programs/first_painters/proxy4/next/depth_test.py) (frozen test of the depth pattern)

---

<a id="real-ink-papyrus-pattern-at-depth"></a>

## 2.8 Real ink and the papyrus pattern at depth

*What ink does · 16 December 2026 · not shown · counted once*

**We asked:** Under real letters, are the skew of grey values and the likeness of neighbouring layers changed at the ink's depth?

**What we did:** A lead seen on one half of the letters was frozen as a test and read once on the other half.

**What came out:** Neither was confirmed: skew -.043 [-.090, +.003] and layer likeness -.002 [-.006, +.002], 0 being no change (97.5 % ranges). No depth module was built.

**Numbers:**

- Skew of values, real ink: **-.0426**
- Neighbouring layers, real ink: **-.0016**

**Told with it:** The labels used were later found to lie about 9 px beside the ink on two scrolls.

**Take away:** A pattern found by looking on one half should be tested once, frozen, on the other.

**Programs:** [first_painters/proxy4/next/depth_test.py](programs/first_painters/proxy4/next/depth_test.py) (frozen one-look test); [first_painters/proxy4/next/layers_where.py](programs/first_painters/proxy4/next/layers_where.py) (finds the layers where differences sit)

---

<a id="critic-cannot-tell-bare-from-real"></a>

## 2.9 A critic that could not see ink either

*Measuring tool · 16 to 17 December 2026 · test was faulty · withdrawn*

**We asked:** Can a network trained to tell painted from real letters show that our ink passes as real?

**What we did:** A critic was trained on paired crops with several views, with a shuffled null and later with bare papyrus in place of paint.

**What came out:** It told paint from real only weakly (depth view .553, .5 = cannot tell). But bare papyrus scored about the same against real (.551 depth, .560 whole letter), so 'no difference' said nothing about the ink. The sentence 'our ink passes as real' was taken back.

**Numbers:**

- Paint against real, depth view (AUC): **.553** [.524,.581]
- Bare papyrus against real: **depth .551, letter .560**

**Told with it:** A first run was stopped earlier because it leaked.

**Take away:** Give every real-or-fake critic bare papyrus as a fake; if it cannot tell that from real, its pass is empty.

**Programs:** [first_painters/proxy4/next/critic.py](programs/first_painters/proxy4/next/critic.py) (trains and reads the critic); [first_painters/proxy4/next/critic_power.py](programs/first_painters/proxy4/next/critic_power.py) (same critic with bare papyrus in place of paint)

---

<a id="strength-decides-if-paint-is-learned"></a>

## 2.10 Weak paint is not learned; strong paint is

*Teaching test · 16 to 17 December 2026 · worked in part · counted once*

**We asked:** Is our paint learned by a small reader at ordinary faint strength, and does that depend on the scroll?

**What we did:** Readers were trained only on painted crops and read on painted crops at other places, gain = score on painted minus on unpainted. Two scrolls, two strengths (.068 and .170), 4 seeds; bar for 'learned' was a gain clearly of .05.

**What came out:** At .068 neither scroll learned (+.015 and +.004 AUC). At .170 PHerc 0139 learned (+.154 [.127, .182]) and 0814 stayed open (+.052 [.037, .066]). Mixing strengths .03 to .17 at training raised the gain on .068 paint by only +.010 [.007, .013].

**Numbers:**

- PHerc 0139 at strength .170, gain on held-out paint: **+.154** [+.127, +.182]
- PHerc 0814 at .068: **+.004**
- PHerc 0814 at .170: **+.052**
- Gain from mixed strengths, both scrolls: **+.010**

**Told with it:** Painted crops only; nothing here is a result on real ink.

**Take away:** Test whether your paint can be learned at all, at the strength you mean to use, before asking whether it helps on real ink.

**Programs:** [first_painters/proxy4/next/dose4.py](programs/first_painters/proxy4/next/dose4.py) (trains the two-scroll, two-strength runs); [first_painters/proxy4/next/read_dose4.py](programs/first_painters/proxy4/next/read_dose4.py) (one-time read); [first_painters/proxy4/next/mix4.py](programs/first_painters/proxy4/next/mix4.py) (mixed-strength training)

---

<a id="bench-reproduces-painted-ink-teaching"></a>

## 2.11 A test bench for whether painted ink teaches

*Teaching test · 17 December 2026 · worked · counted twice*

**We asked:** We wanted an independent bench that reproduces our earlier finding on whether a small reader learns painted ink, before using it to tune painters.

**What we did:** The bench re-scored sixteen existing readers on PHerc 0814 painted crops, then trained its own readers on two recipes and re-scored 3D readers. The gain is the area under the ROC curve on a painted crop minus that on the same crop unpainted, on places not trained on.

**What came out:** It reproduced the earlier outcomes: at paint strength .170 the reader learned (+.148 [+.102, +.194]; earlier +.131), at .068 it did not reach the bar (+.0035). Paint with pixels shuffled gave +.004 (no gain).

**Numbers:**

- own readers, stronger paint, gain on unseen places: **+.1478** [+.1020, +.1935]
- own readers, weaker paint: **+.0035** [+.0014, +.0103] (earlier range)
- shuffled-paint control: **+.0039**
- 3D re-score of earlier readers: **+0.093** [+0.078, +0.108]

**Told with it:** This measures finding painted ink on painted crops of public training halves, not real ink. The bench reused the original code parts for scoring, and the weaker-paint readers also memorised their own spots.

**Take away:** Reproducing a result with independent training before tuning on it is cheap insurance, but learning painted ink says nothing about reading real ink.

**Programs:** [bench/bench.py](programs/bench/bench.py) (re-scores existing readers and builds crops); [bench/bench2.py](programs/bench/bench2.py) (trains and reads the bench's own readers); [bench/bench3d.py](programs/bench/bench3d.py) (re-scores the 3D readers); [bench/teacher_power.py](programs/bench/teacher_power.py) (sizes the smallest detectable difference)

---

<a id="letter-swap-removes-place-memory"></a>

## 2.12 Swapping two letters stops readers remembering places

*Teaching test · 17 December 2026 · worked · counted once*

**We asked:** How do we stop a reader from remembering the papyrus spot instead of learning the painted ink?

**What we did:** First, paired blanks: each painted spot also appears unpainted. Then the letter swap: two different letters on the same spot, and only the pixels belonging to exactly one of them are labelled. Memory was measured on unpainted spots from training (0 = none).

**What came out:** Paired blanks did not work: memory +.236 to +.219. With the swap it went from +.191 to -.022 and the gain on held-out paint at PHerc 0814 rose from +.006 to +.046, still too hard to learn; at strength .170 it reached +.130, learned.

**Numbers:**

- Memory with paired blanks: **+.236 to +.219**
- Memory with the letter swap: **+.191 to -.022**
- Gain at .068, swap minus usual: **+.040**
- Swap at .170, PHerc 0814: **+.130**

**Told with it:** Painted crops, tuning ground, 4 seeds. A blank twin alone still paid the reader for knowing the place.

**Take away:** If the same spot is shown with and without ink, make place useless for the label: swap two outlines and label only where they differ.

**Programs:** [first_painters/proxy4/next/swap4.py](programs/first_painters/proxy4/next/swap4.py) (builds swap pairs and trains); [first_painters/proxy4/next/pair4.py](programs/first_painters/proxy4/next/pair4.py) (paired blank version); [first_painters/proxy4/next/read_swap4.py](programs/first_painters/proxy4/next/read_swap4.py) (one-time read); [first_painters/proxy4/next/census_swap4.py](programs/first_painters/proxy4/next/census_swap4.py) (checks what perfect memory would score)

---

<a id="why-one-scroll-is-harder"></a>

## 2.13 Why paint is learned on one scroll, not another

*Teaching test · 17 December 2026 · not shown · first look*

**We asked:** At the same paint strength, why does the small reader learn paint about three times better on PHerc 0139 than on 0814?

**What we did:** A list of suspected causes was filed first (visibility to a weak probe, depth, outlines, texture, memory of training spots, reuse of host papyrus) and checked on stored runs.

**What came out:** The readers' memory of their own training spots differed most: +.203 on 0814 against +.039 on 0139. A weak probe saw the paint equally well on both. 0814 had fewer places and 4.1 times more reuse of host papyrus, but reuse per place did not account for the memory. The cause was not shown.

**Numbers:**

- Memory of own spots, 0814 against 0139: **+.203 and +.039**
- Reuse of host papyrus: **4.1x**
- 0814's memory at matched draws per place: **+.200 against +.039**

**Told with it:** Report only, unproven: the two halves differ in several things at once.

**Take away:** Measure how much a reader remembers its training spots; it can hide whether paint is learnable.

**Programs:** [strength_scale/why/t2_memory.py](programs/strength_scale/why/t2_memory.py) (memory of training spots); [strength_scale/why/t6_probe.py](programs/strength_scale/why/t6_probe.py) (weak probe for paint visibility); [strength_scale/why/t1_counts.py](programs/strength_scale/why/t1_counts.py) (counts places and reuse)

---

<a id="3d-reader-learns-the-paint"></a>

## 2.14 A reader with a 3D front learns faint paint

*Teaching test · 17 December 2026 · worked · counted twice*

**We asked:** Can a reader that looks across depth layers first learn paint the flat reader could not?

**What we did:** The same swap-pair paint, scored on held-out painted crops with a 3D-front network. As a self-proof the same seeds were then trained at a quarter strength.

**What came out:** At .068 on PHerc 0814 the gain was +.093 [.078, .108] (the flat reader: +.046), and on 0139 at .170 +.363. At a quarter strength it fell to +.017, too hard to learn; full strength gave +.090 again, as expected.

**Numbers:**

- PHerc 0814 at .068: **+.093**
- PHerc 0139 at .170: **+.363**
- Quarter strength: **+.017**

**Told with it:** Painted crops, not a result on real ink. The 3D reader's scores depend on what else is in the crop.

**Take away:** A reader that keeps depth reads thin ink layers that a flat-input reader loses.

**Programs:** [first_painters/proxy4/next/train3d.py](programs/first_painters/proxy4/next/train3d.py) (trains the 3D-front reader); [first_painters/proxy4/next/read_learn3d.py](programs/first_painters/proxy4/next/read_learn3d.py) (one-time read on painted crops); [first_painters/proxy4/next/read_learn3q.py](programs/first_painters/proxy4/next/read_learn3q.py) (quarter-strength self-proof)

---

<a id="cue-and-brightness-in-paint-readers"></a>

## 2.15 Paint-taught readers follow brightness

*What readers see · 17 December 2026 · worked · counted once*

**We asked:** Do readers taught on our paint answer to the ink pattern, or to side effects such as brightness and shuffled values?

**What we did:** One control shuffled values inside the painted area with strength zero. A second asked, on real letters, how the readers' preference changes with the patch's brightness, beside readers taught on real labels.

**What came out:** The shuffle-only control gave +.016 [.007, .025], 17 % of the paint's +.093. On real letters paint-taught readers followed brightness (+.089 per standard deviation [.070, .109]); real-label readers did not (-.012 [-.030, +.005]). Of the paint readers' finding, +.047 was left at equal brightness.

**Numbers:**

- Shuffled values, no ink: **+.016, 17 %** [.007,.025]
- Following brightness, paint readers and real-label readers: **+.089 and -.012**
- Left at equal brightness: **+.047**

**Told with it:** Small readers, development letters.

**Take away:** Paint that is brighter than its papyrus teaches 'bright means ink'; score letters that are not brighter apart.

**Programs:** [first_painters/proxy4/next/cue3d.py](programs/first_painters/proxy4/next/cue3d.py) (shuffled-value control); [first_painters/proxy4/next/bright_proof.py](programs/first_painters/proxy4/next/bright_proof.py) (brightness dependence of each reader); [first_painters/proxy4/next/decoy.py](programs/first_painters/proxy4/next/decoy.py) (bright decoys without ink)

---

<a id="real-ink-core-against-paint"></a>

## 2.16 No mark of faint real ink in stroke cores

*What ink does · 17 December 2026 · not shown · counted twice*

**We asked:** Which of eight properties does the core of real faint strokes on PHerc 0814 have that our paint lacks?

**What we did:** Level, spread, skew, speck size, fine texture, layer likeness, depth tilt and fibre direction were measured in stroke cores against label-free spots of the same window, for real letters and for the paint.

**What came out:** All eight showed no gap at 99.4 %, and the test was too small to mean a match: in level it could not tell today's paint from no paint or from double paint. The outlined cores were not measurably brighter than their bare spots (-.025 [-.177, +.098]); on 0139 they were (+.178 [.115, .243]).

**Numbers:**

- Properties with no gap: **all eight**
- Core brightness, PHerc 0814: **-.025**
- Core brightness, PHerc 0139, printed only: **+.178**

**Told with it:** 86 letters on 31 places, effective 12.6; outlines chosen by another model.

**Take away:** A 'no gap' from a small set is not evidence of a match; state what size of gap it could exclude.

**Programs:** [strength_scale/core/core_props.py](../1-first-painters/programs/strength_scale/core/core_props.py) (eight core measures for real and painted letters)

---

<a id="ink-strength-scale-across-scrolls"></a>

## 2.17 Faint ink's strength scale reads zero on one scroll

*Measuring tool · 17 December 2026 · worked in part · first look*

**We asked:** On the strength scale our painter uses, how strong is the labelled ink of each public scroll?

**What we did:** The painter's depth weights were applied to real labelled pieces and matched blank papyrus, and the earlier numbers reproduced by new code.

**What came out:** The scale read +.170 [.124, .217] for PHerc 0139 and -.008 [-.066, +.068] for 0814 (0 = like bare papyrus). The weights are positive on every layer from 0 to 12, so ink of another depth shape can read near zero.

**Numbers:**

- Strength on 0139 and 0814: **+.170 and -.008**
- Shape of the weights: **positive on layers 0 to 12**

**Told with it:** Report only. Teacher-labelled pieces; the labels were later found shifted on 0139 and 0814.

**Take away:** A strength number made of fixed depth weights depends on those weights; 'zero' is not 'no ink'.

**Programs:** [strength_scale/scale.py](programs/strength_scale/scale.py) (puts labelled pieces on the strength scale); [strength_scale/report.py](programs/strength_scale/report.py) (prints the numbers and checks)

---

<a id="property-readers-rely-on"></a>

## 2.18 No property of faint ink shown to be needed

*What readers see · 17 to 18 December 2026 · not shown · counted once*

**We asked:** Which property of real faint letters do frozen real-ink readers rely on, so that paint must have it?

**What we did:** One property at a time (fine, middle and coarse texture, spread, depth layers) was removed from real letters, with the same operation on bare twins. A first version pasted detail from other papyrus; a third changed the letter in place.

**What came out:** No property was shown to be needed. The fine and middle texture drops came from the operation itself (bare twins fell too: +.169 and +.095), an audit voided those lines until re-read, and depth blur changed the score by +.004. The missing ingredient was not found.

**Numbers:**

- Drop of the bare twin, fine and middle: **+.169 and +.095**
- Edge letters that voided two lines: **28.0 %**
- Overall: **not found**

**Told with it:** Faint letters of one scroll, on a half that had already been scored.

**Take away:** Apply every removal to bare papyrus too; many 'needed' properties are traces of the removal.

**Programs:** [strength_scale/ingredient/ingredient.py](../1-first-painters/programs/strength_scale/ingredient/ingredient.py) (removes one property from real letters); [strength_scale/ingredient/look3.py](programs/strength_scale/ingredient/look3.py) (in-place version); [strength_scale/ingredient/audit_mix.py](programs/strength_scale/ingredient/audit_mix.py) (audits the splicing operation)

---

<a id="moved-letters-do-not-stand-for-untouched-ones"></a>

## 2.19 Moved letters do not stand for untouched ones

*What readers see · 17 December 2026 · worked in part · first look*

**We asked:** If two readers agree on moved letters, do they agree on letters in their own place?

**What we did:** Readers taught on paint and readers taught on real ink were compared on PHerc 0814, once on real letters that had been moved and once on letters nobody had touched.

**What came out:** On moved letters the two looked alike. On untouched letters the paint-taught reader was behind by .0965 [-.1698, -.0275] (0 = no difference).

**Numbers:**

- paint-taught less real-taught, untouched letters: **-.0965** [-.1698, -.0275]

**Told with it:** Read once and never checked by a second program.

**Take away:** Test on letters in their own place. A test on moved letters can hide a difference.

---

<a id="readers-moved-real-vs-painted-letters"></a>

## 2.20 What readers see: moved real letters versus painted

*What readers see · 18 to 19 December 2026 · test was faulty · counted once*

**We asked:** We wanted to know what frozen real-ink readers respond to in real faint letters moved onto bare papyrus, compared with the same outlines painted by three calculated painters.

**What we did:** Eight of our small readers, trained on real ink and then frozen, scored bare hosts from public scrolls with three painted versions, a real letter pasted in, and a same-shaped patch of bare papyrus pasted in. The planned statistic took the readers as repeats and resampled places.

**What came out:** All three planned controls missed, so the planned reading is not shown to see anything. Beside it, a letter-shaped paste of bare papyrus alone gave .77 [.67, .88] of the response to a pasted real letter (zero would mean the paste is not seen).

**Numbers:**

- controls of the planned test: **all missed**
- share of the pasted-letter response that a bare-papyrus paste alone gives (after the fact): **.77** [.67, .88]
- pasted real letter minus pasted bare papyrus, reader score: **+.0216** [+.0116, +.0319]

**Told with it:** The readers disagree strongly, one having the opposite sign. The share of .77 was computed after the fact and does not hold on the second measure we used.

**Take away:** Pasting real ink onto other papyrus also pastes a foreign patch that readers notice. Run a bare-papyrus paste as a placebo before reading any paste test.

**Later:** Later pages confirmed that the paste itself is seen and suspended the real-ink yardstick built on it.

**Programs:** [readereye/readereye.py](programs/readereye/readereye.py) (scores bare, painted, pasted-letter and pasted-papyrus versions); [readereye/lines_readereye.py](programs/readereye/lines_readereye.py) (computes the planned control and difference lines); [readereye/posthoc_beside.py](programs/readereye/posthoc_beside.py) (after-the-fact paste share and physical descriptors)

---

<a id="real-faint-ink-fine-texture"></a>

## 2.21 Does real faint ink change fine papyrus texture?

*What ink does · 18 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether the fine surface detail of the CT is damped or raised inside real faint letters compared with bare papyrus nearby.

**What we did:** On PHerc 0139 and 0814 we measured the fine-detail strength of the CT inside each letter core and the same pixels moved to nearby bare sites. A second set of fresh letters re-tested a rise seen just above the surface, and a third line compared strong with faint ink.

**What came out:** No damping was seen at the surface band (ratio 1.023 [0.991, 1.053], 1 = no change; open against a 5 % band). A rise in the four layers above the surface replicated (1.079 [1.018, 1.134], 449 letters), but it is not shown to be more than the ink simply being brighter (a check not planned in advance). Strong ink did not differ from faint (0.981 [0.942, 1.021]).

**Numbers:**

- texture ratio, letter over bare sites, surface band: **1.023** [0.991, 1.053]
- texture ratio in layers s+1..s+4, fresh letters: **1.079** [1.018, 1.134]
- what remains after removing brightness scaling (not planned): **+.018** [−.030, +.060]
- strong over faint ink texture ratio: **.981** [.942, 1.021]

**Told with it:** The confirmed rise is effectively PHerc 0139 only and its lower end nears zero under a bootstrap that also resamples letters. Brightness and a half-layer depth offset are both unexcluded explanations.

**Take away:** Do not add fine texture to painted ink on this evidence, and do not damp it: the measured extra detail goes with extra brightness.

**Programs:** [tratio/tratio.py](programs/tratio/tratio.py) (texture ratio with placebo and dose calibration); [tratio2/tr2.py](programs/tratio2/tr2.py) (fresh-letter layer test and strength comparison)

---

<a id="smooth-ink-layer-and-texture-on-readers"></a>

## 2.22 Readers: smooth texture and a brightness layer

*What readers see · 18 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether real-ink readers react to fine texture, to letter shape, and to an ink layer of real faint ink's measured size.

**What we did:** On bare hosts we damped or boosted fine surface detail under a letter outline, an ellipse and a turned outline. Separately we planted, inside letter outlines, real faint ink's per-layer brightness rise as a smooth add, as a multiplication (detail rises too) and as a one-layer shift.

**What came out:** Damping fine detail to half raised the score by about +.05 for letter, ellipse and turned outline alike (not shown at the planned level on the deciding readers). The smooth brightness layer was seen: +.0063 [+.0016, +.0111] at real size and +.0215 at twice it, over 8 readers; multiplying instead of adding made no shown difference.

**Numbers:**

- score change, fine detail damped to half, letter outline: **+.049** [−.010, +.109]
- same change over the whole tile: **+.273** [+.208, +.338]
- smooth brightness layer at real size minus bare: **+.0063** [+.0016, +.0111]
- multiplied minus added layer: **−.0011** [−.0060, +.0038]

**Told with it:** "Seen" means only that these readers' score moves; it says nothing about ink. The letter and ellipse twins overlap heavily, so shape sensitivity is unproven either way.

**Take away:** A reader can be pushed toward "ink" just by smoothing papyrus over a large area. Check painted data for texture changes, and compare any shaped effect with a same-size blob.

**Programs:** [tplant/tplant.py](programs/tplant/tplant.py) (plants texture changes under letter, blob and turned masks); [plant3/plant3.py](programs/plant3/plant3.py) (plants added, multiplied and shifted ink layers); [plant3/rz.py](programs/plant3/rz.py) (measures real faint ink per-layer rise)

---

<a id="measured-profile-paint-mr-gates"></a>

## 2.23 Painting real ink's measured brightness and texture profile

*Calculated ink · 18 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether paint that adds real faint ink's measured per-layer brightness (and then also its texture) is seen by real-ink readers and is no easier to tell from real ink than bare papyrus.

**What we did:** Painter MR adds, inside a letter outline, the measured mean rise per depth layer; MR2 also boosts fine and middle detail to the measured amounts. Each had to score at least +.006 above bare on eight frozen readers, and a simple classifier over 24 statistics checked it against 751 real letters.

**What came out:** MR was seen but just under the bar: +.0050 [+.0007, +.0093]. MR2 averaged +.0149 [-.0035, +.0334] but the readers disagreed, so it was not seen. The classifier told MR from real with accuracy .615 and MR2 .570, against .613 for unpainted papyrus (.5 is guessing).

**Numbers:**

- MR score rise over bare: **+.0050** [+.0007, +.0093]
- MR2 score rise over bare: **+.0149** [-.0035, +.0334]
- classifier accuracy, MR versus unpainted: **.615 vs .613**
- classifier accuracy, MR2: **.570** [.524, .614]

**Told with it:** Passing the classifier gate is not a certificate of realism: unpainted papyrus passes it too. The classifier only sees average shifts, and MR2's pooled gain depends on pooling two halves whose errors cancel.

**Take away:** Painting the measured brightness profile removes the strong giveaway of a box-shaped depth profile (accuracy .90 for the box). Set a reader bar with reader-to-reader disagreement in mind.

**Programs:** [mr/mr.py](programs/mr/mr.py) (paints the measured brightness profile and scores it); [mr2/mr2.py](programs/mr2/mr2.py) (adds measured texture and scores it); [mr2/gate_gains.py](programs/mr2/gate_gains.py) (solves texture gains without any reader); [mr2/meter_mr2.py](programs/mr2/meter_mr2.py) (classifier of painted against real letters); [mr/rw.py](programs/mr/rw.py) (measures the per-layer brightness profile)

---

<a id="paint-following-surface-bumps"></a>

## 2.24 Does ink that follows surface bumps look realer?

*Calculated ink · 18 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether readers see paint displaced along the papyrus surface relief as more like real ink than flat paint.

**What we did:** On 436 bare hosts next to real letters we painted the same ink mass flat, or moved in depth along an estimated coarse surface relief, rendered with sub-layer or whole-layer steps, and scored all versions with eight frozen readers.

**What came out:** The relief-following paint was seen (+.0135 [+.0034, +.0237]) but was not shown to beat flat painters, and the same ink laid flat in two sharp layers scored higher (difference -.0088 [-.0159, -.0016]). Rendering in whole-layer steps gave -.0009, so rendering alone moved the readers as much as the effect.

**Numbers:**

- relief-following paint minus bare: **+.0135** [+.0034, +.0237]
- relief-following minus flat painter: **+.0049** [-.0050, +.0149]
- effect of sub-layer versus whole-layer rendering: **+.0144** [+.0021, +.0267]
- relief-following minus the same ink flat: **-.0088** [-.0159, -.0016]

**Told with it:** The relief used was coarse and largely estimation noise, so ink following the true fibre-scale surface remains untested. The separate classifier check failed its own gate and gives no ranking.

**Take away:** Frozen readers react strongly to how paint is rendered in depth. Test a rendering change on its own before crediting a physical idea.

**Programs:** [hug/hug.py](programs/hug/hug.py) (paints flat and relief-following arms and scores them); [hug/hug_meter.py](programs/hug/hug_meter.py) (classifier comparison against real letters); [hug/prep_hug.py](programs/hug/prep_hug.py) (prepares bare host windows)

---

<a id="painted-training-letters-versus-real-basics"></a>

## 2.25 Basic checks of painted training letters against real

*Measuring tool · 18 December 2026 · worked · counted once*

**We asked:** We wanted to know, without any reader, how the painted letters we trained on differ from real faint letters in size, depth, halo, labels and context.

**What we did:** We measured 600 painted views per painter version and 449 real faint letters with the same statistics: paint footprint, share of the label kept, per-layer brightness, core dose, size, texture and neighbouring ink.

**What came out:** Synthetic letters were 2.8 times larger in area than real faint ones (3 834 vs 1 381 pixels) because most donor letters were mid or strong. A third of each painted letter's own label was ignored, some painters' halo reached 22 to 24 px where real ink is at zero, and three painters put all brightness on two layers while real ink spreads over four.

**Numbers:**

- label area, painted versus real letters, pixels: **3 834 vs 1 381** real [1 152, 1 628]
- share of the letter label kept: **.66**
- real letters with other ink within 24 px: **.44 (198 / 449)**
- painted views with real ink within 24 px: **.077**

**Told with it:** "Not flagged" means not shown different, not matched. The brightness and dose excesses depend on an estimated surface and on which real letter set is used, and are unproven in level.

**Take away:** Before blaming the reader, compare painted and real examples on plain things: size, label coverage, halo, depth and context. We found large mismatches there.

**Programs:** [basics/basics.py](programs/basics/basics.py) (measures painted and real letters on the same statistics); [basics/analyze.py](programs/basics/analyze.py) (tables and flags); [basics/probe.py](programs/basics/probe.py) (extra checks of the training views)

---

<a id="depth-of-real-ink-and-surface-estimate"></a>

## 2.26 Where real faint ink sits in depth

*What ink does · 18 to 19 December 2026 · not shown · counted once*

**We asked:** We wanted to know which surface estimate to hang painted ink on, how deep real faint ink reaches, and whether its labels are shifted sideways.

**What we did:** On 449 real faint letters we aligned the letter-minus-bare depth profile on five surface estimators, tested whether ink pulls an estimator, summed the faint contrast on the papyrus side of the main layers, and searched for a label offset of up to several pixels.

**What came out:** No surface estimator was shown better than another; the one most used by our earlier painters failed its pull control. A faint plateau below the surface summed to +.137 [-.055, +.328] (log brightness), not shown, and a label offset was not shown in either of two searches.

**Numbers:**

- peak of the depth profile on the chosen surface estimate: **.098** [.060, .148]
- plateau sum, real letter minus bare: **+.137** [−.055, +.328]
- gain from the best label shift, grey levels: **+.93** [−1.05, +3.22]
- spread of one surface estimate against each letter's own peak, layers: **4.89**

**Told with it:** The plateau size changes by a factor of about 2.6 with the choice of surface estimate, and the label searches could not have resolved an offset of 1 to 2 px. A follow-up comparison of the surface frame on painted hosts failed its control.

**Take away:** The depth frame of faint ink is the weak point: with letter-to-letter noise this large, several hundred letters did not settle where the ink sits.

**Programs:** [depth/depth.py](programs/depth/depth.py) (extracts depth profiles under five surface estimators); [depth/analyze.py](programs/depth/analyze.py) (estimator comparison and pull control); [plateau/plateau.py](programs/plateau/plateau.py) (tests the faint plateau below the surface); [labelcheck/labelcheck.py](programs/labelcheck/labelcheck.py) (searches for a label offset); [depth2/depth2.py](programs/depth2/depth2.py) (compares surface frames on painted hosts and real letters)

---

<a id="texture-profile-by-depth-gapfill"></a>

## 2.27 Is real faint ink smoother than its brightness?

*What ink does · 18 December 2026 · worked in part · counted once*

**We asked:** We wanted to know, layer by layer, whether faint ink changes texture relative to brightness, as a setting for a painter.

**What we did:** On 449 real faint letters we compared the relative detail (detail divided by brightness) inside the letter core with a surrounding ring, and did the same on bare papyrus as a placebo.

**What came out:** Fine detail in the two main ink layers was relatively smoother, -.094 [-.140, -.053] (log ratio, 0 = no change), against -.034 [-.074, +.014] on bare papyrus. Middle-scale detail and the top layers were not shown, because the bare-papyrus placebo gave the same pattern.

**Numbers:**

- fine relative detail, letter core against ring: **−.094** [−.140, −.053]
- same on bare papyrus (placebo): **−.034** [−.074, +.014]
- letter minus placebo, fine detail: **−.066** [−.131, −.010]

**Told with it:** The surrounding ring is not a neutral reference: bare papyrus shows an offset of its own. The placebo is about a third of the letter value.

**Take away:** Comparing a small core with a large ring biases texture statistics. Always run the same core and ring on bare papyrus.

**Programs:** [gapfill/gapfill.py](programs/gapfill/gapfill.py) (core against ring texture by depth, with placebo); [gapfill/posthoc_lp.py](programs/gapfill/posthoc_lp.py) (letter minus placebo per layer, after the fact)

---

<a id="first-paint-judge-gave-no-word"></a>

## 2.28 A first judge for paint failed its controls

*Measuring tool · 18 December 2026 · test was faulty · void*

**We asked:** Can a few frozen readers tell whether they see a paint, so that bad paints can be dropped quickly?

**What we did:** Four frozen readers of real ink scored 400 items of the current paint on faint PHerc 0814 settings. A paint 2.5 times as strong was the known-good control and a twin without ink the known-bad one.

**What came out:** The strong paint was not seen (+.003 [-.016, +.021]) and the ink-free twin read a little (+.007 [+.001, +.014]), so the judge gave no word. A real letter pasted over bare papyrus read +.056 under the same readers.

**Numbers:**

- known-good control, paint 2.5 times as strong: **+.003** [-.016, +.021]
- known-bad control, twin without ink: **+.007** [+.001, +.014]
- real pasted letter under the same readers: **+.056** [+.017, +.095]

**Told with it:** The items differed from the real-letter ones in places and outlines; the strong control is only the paint scaled.

**Take away:** A judge needs a known-good case it sees and a known-bad case it rejects before any paint is dropped on its word.

**Programs:** [judge/judge.py](programs/judge/judge.py) (scores painted items with the frozen readers)

---

<a id="which-letters-do-readers-see"></a>

## 2.29 Which faint real letters do readers see?

*What readers see · 18 December 2026 · not shown · counted once*

**We asked:** Which measurable property of a faint real letter goes with how strongly readers see it, without editing anything?

**What we did:** For 512 faint letters of PHerc 0139 and 0814, nine properties fixed beforehand were related to each letter's score against bare spots nearby. We also measured where the readers' input gradient lies.

**What came out:** The readers saw these letters weakly (+.025 [+.006, +.044]; 0 = not at all). Only stroke width went with being seen, and that was fragile. Brightness, depth, texture, edge and crackle were not shown to matter.

**Numbers:**

- faint letters against bare spots nearby: **+.025** [+.006, +.044]
- effect of stroke width per standard step: **+.018** [+.0006, +.040]
- share of input-gradient energy finer than 6.3 px: **86 %**

**Told with it:** Faint letters only, 14 windows of one kind left out, the width word rests on a handful of bootstrap draws.

**Take away:** Natural differences between letters did not name anything a painter should copy.

**Programs:** [efree/efree.py](programs/efree/efree.py) (relates letter properties to reader scores); [efree/grad_lowmem.py](programs/efree/grad_lowmem.py) (input gradients of the readers)

---

<a id="surroundings-of-seen-letters"></a>

## 2.30 Do a letter's surroundings decide if it's seen?

*What readers see · 18 December 2026 · not shown · counted once*

**We asked:** Is a faint real letter seen better when the papyrus around it has more or less fine or middle detail?

**What we did:** For the same 512 faint letters, texture in five rings from the stroke's edge out to 40 px was related to each letter's score, with a placebo built from bare spots.

**What came out:** None of the 10 ring properties was shown; the largest was -.0096 [-.0292, +.0080] per standard step, and the placebo slopes were as large.

**Numbers:**

- largest ring effect: **-.0096** [-.0292, +.0080]
- control, letters against bare spots: **+.025** [+.006, +.044]

**Told with it:** The intervals are about as wide as the whole effect, so this does not show that readers ignore the surroundings. Correlation only.

**Take away:** No reason was found to paint a halo round letters.

**Programs:** [halo/halo.py](programs/halo/halo.py) (relates ring texture to reader scores)

---

<a id="does-paint-sit-where-readers-look"></a>

## 2.31 Does the paint change what readers are sensitive to?

*Measuring tool · 18 December 2026 · worked in part · first look*

**We asked:** Does a painted change lie along the directions in the scan that real-ink readers react to?

**What we did:** We took the readers' gradient at 200 real faint letters and projected onto it the current paint, two variants, a smooth made-up ink and the real letter's own difference from a smooth estimate.

**What came out:** The paint was less aligned with the gradient than the real letter's difference (.0007 against .0024), but the size of the gap is not settled, and that difference could not be told apart from papyrus texture.

**Numbers:**

- alignment of the paint with the gradient: **.0007** [.0002, .0012]
- alignment of the real letter's difference: **.0024** [.0012, .0035]

**Told with it:** Report only. 3 of 200 paint placements were off, and the averaging over depth biases the paint's figure low.

**Take away:** A gradient-based measure of a paint depends heavily on its threshold and averaging; check it on a few letters by hand.

**Programs:** [efree/reach.py](programs/efree/reach.py) (projects painted changes onto the readers' gradient)

---

<a id="moving-the-difference-failed-by-construction"></a>

## 2.32 Moving ink as a difference from smooth papyrus

*Mixed ink · 18 December 2026 · did not work · first look*

**We asked:** Can a real letter's ink be taken as its difference from a smooth estimate of the papyrus and added elsewhere?

**What we did:** The ink was to be the scan minus an estimate of the papyrus under it, added onto another spot. A dry run used made-up input only.

**What came out:** The design failed before any real run: the estimate missed the scan by 38 to 40 grey levels rms against 1 to 3 grey levels of ink, so the 'ink' was papyrus texture, and readers reacted strongly to added texture.

**Numbers:**

- error of the papyrus estimate against the size of ink: **38-40 grey rms against 1-3**
- reader response to added texture alone: **-.30**

**Told with it:** Made-up input only; a second version was drafted and never run.

**Take away:** Ink cannot be separated from papyrus by subtracting an estimate that is far rougher than the ink is strong.

**Programs:** [transplant/transplant.py](programs/transplant/transplant.py) (the dry run); [transplant/tx2.py](programs/transplant/tx2.py) (unrun second version)

---

<a id="readers-score-painter-as-share-of-real"></a>

## 2.33 Painter version FE3 against real ink, by readers

*What readers see · 19 December 2026 · worked in part · withdrawn*

**We asked:** We wanted to know how strongly frozen real-ink readers respond to our painter (version FE3) compared with a real faint letter, and whether more strength or another depth fixes the gap.

**What we did:** The paint's rise in the eight readers' mean score was divided by the rise from a pasted real letter minus a pasted bare patch (1 means as strong as real). We then repainted with the depth window moved, with 1.5 times the level, and re-aimed at the surface estimated under each letter.

**What came out:** FE3 read .30 [.17, .56] of real on 275 hosts in 33 places. Level x1.5 read .54 [.32, 1.04] and beat FE3; moving the window deeper read .12 [.04, .27]; re-aiming under the letter changed the share by -.028 [-.118, +.079], not shown.

**Numbers:**

- FE3 response as a share of real (later suspended): **0.30** [0.17, 0.56]
- gain in share from 1.5 times the paint level: **+.24** [+.14, +.48]
- share with the depth window moved deeper: **.12** [.04, .27]
- change in share from re-aiming at the surface under the letter: **−.028** [−.118, +.079]
- rise in the readers' score: painter FE3, moved real ink: **+.0064 and +.0216**

**Told with it:** The absolute shares and every "weaker than real" statement were suspended the same morning, because the reference failed a placebo. Only the differences between paint versions stand, and they cover place sampling with the readers held fixed.

**Take away:** Against frozen readers, paint level mattered and our guesses about depth alignment did not close the gap. Do not quote a paint-to-real ratio before the reference has passed a placebo.

**Later:** The absolute scale was suspended later on 19 December (the paste alone moved the readers 3.4 times as much as the reference).

**Programs:** [readereye/readereye2.py](programs/readereye/readereye2.py) (paints the variants and scores them with the eight readers); [readereye/d1_lines.py](programs/readereye/d1_lines.py) (strength and depth-window lines); [readereye/d9_lines.py](programs/readereye/d9_lines.py) (re-aiming at the surface under each letter); [readereye/r2_lines.py](programs/readereye/r2_lines.py) (FE3 share of real ink)

---

<a id="which-ink-property-readers-use"></a>

## 2.34 Which property of real ink do readers use?

*What readers see · 19 December 2026 · not shown · counted once*

**We asked:** We wanted to know which property of real ink the readers rely on: texture inside the letter, depth profile, or faint brightness outside the painted layers.

**What we did:** We removed properties from pasted real letters one at a time (within-letter texture, fine detail, phases, depth profile) and applied the same removal to the pasted bare patch. We also added to painter FE3 real ink's edge depth profile, or real ink's faint plateau beyond its depth window, at matched total dose.

**What came out:** All four removals were unresolved, and no property was shown as needed or unneeded. The edge profile gave -.020 [-.054, +.008] and the plateau -.044 [-.100, +.001] in the paint's share of real, both not shown; putting the same extra dose into the core instead read .395 higher than putting it outside.

**Numbers:**

- share of the ink response surviving removal of within-letter texture: **.13** [−.56, .70]
- effect of real edge depth profile at equal dose: **−.020** [−.054, +.008]
- effect of adding the plateau outside the depth window: **−.044** [−.100, +.001]
- plateau outside versus the same dose in the core: **−.395** [−.736, −.247]

**Told with it:** The removals disturbed the score about 3 to 11 times as much as the ink itself does, and responses do not add on a pasted base. Shares use a real-ink reference that was later suspended; the sign of the differences does not depend on it.

**Take away:** Ablating real ink inside a paste is a weak probe when the edit itself moves the reader far more than the ink. Among what we tried, core dose moved these readers and dose outside the core did not.

**Programs:** [readereye/readereye2.py](programs/readereye/readereye2.py) (builds ablated and re-profiled versions and scores them); [readereye/d3_lines.py](programs/readereye/d3_lines.py) (the four removal lines); [readereye/d5_lines.py](programs/readereye/d5_lines.py) (edge profile at equal dose); [readereye/d7_lines.py](programs/readereye/d7_lines.py) (plateau and core-dose lines)

---

<a id="real-ink-reference-fails-placebo"></a>

## 2.35 The real-ink yardstick failed its own placebo

*Measuring tool · 19 December 2026 · did not work · counted once*

**We asked:** We wanted a real-ink reference, with a placebo that reads zero, against which readers could grade painted ink.

**What we did:** We scored a letter-shaped paste of bare papyrus against the untouched host, added the real letter's voxel difference to the bare host as a positive control, then tried two rebuilt references: real letters scored where they sit, and a soft-edged paste.

**What came out:** The bare paste raised the score by +.073 [+.058, +.091], 3.4 times the ink reference (+.022). The added-difference control was unresolved at .956 [-.286, 2.839] of real, and neither rebuilt reference passed its placebo, so no yardstick remained.

**Numbers:**

- score rise from pasting bare papyrus only: **+.0734** [+.0576, +.0910]
- added real difference as a share of real (positive control): **.956** [−.286, 2.839]
- placebo of the in-place reference: **+.0016** [−.0226, +.0255]
- placebo of the soft-edged paste: **+.0497** [+.0346, +.0662]

**Told with it:** The bare-paste value had been seen before the test was filed, so that line was not blind. The in-place placebo is near zero but too wide to show there is no bias.

**Take away:** A score ratio between paint and real ink needs a reference that passes a placebo. With these readers and about 270 hosts we did not get one.

**Programs:** [readereye/readereye2.py](programs/readereye/readereye2.py) (paste, added-difference, in-place and feathered-paste passes); [readereye/swap_lines.py](programs/readereye/swap_lines.py) (bare-paste placebo); [readereye/d11_lines.py](programs/readereye/d11_lines.py) (added-difference positive control); [readereye/ref_lines.py](programs/readereye/ref_lines.py) (the two rebuilt references and their placebos)

---

<a id="difference-table-painter-fe3"></a>

## 2.36 A difference table for painter version FE3

*Measuring tool · 19 December 2026 · worked in part · first look*

**We asked:** We wanted a fixed table showing, statistic by statistic, where painter version FE3 lies outside the spread of real faint ink.

**What we did:** We measured 35 statistics (shape, depth profile, dose, edge fall-off, texture, brightness, context) on painted and real letters, with a real-against-real null and planted errors to show which rows can detect anything.

**What came out:** After fixes made the same night, 34 of 35 rows matched within real ink's 99 % spread and all 20 gating rows matched on two seeds. The one mismatch was training-crop contrast, about 4 % low. Real's spread is wide: core dose spans .035 to .132.

**Numbers:**

- gating rows matching, both seeds: **20 of 20**
- crop contrast, painted versus real: **.573 / .576 vs .598** [.584, .611]
- real ink, brightness in the core, spread: **.035 to .132**

**Told with it:** The matching rows are partly by construction: FE3's depth and level were fitted to real, and a checker fix and a re-setting were made after seeing red rows. The level rows cannot detect a 1.5 times dose change.

**Take away:** A match within real's spread is not identity, and rows fitted from real data are not independent tests. Plant errors first to know which rows can fail.

**Later:** The same night, reader tests still responded to FE3 differently from pasted real ink, on a yardstick that was itself later suspended.

**Programs:** [difftable/difftable.py](programs/difftable/difftable.py) (computes the 35 statistics, null and planted controls); [difftable/combine.py](programs/difftable/combine.py) (combines seeds into pass or fail)

---

<a id="paint-target-rule-across-places"></a>

## 2.37 Can paint settings carry to unseen papyrus?

*Calculated ink · 19 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether a rule that needs no labels on the new papyrus can set painter targets measured on one set of places or scroll and keep them right on another.

**What we did:** We fitted three simple host rules on one half of the places and compared their predicted area, context, dose and depth profile with real faint ink on the other half. A separate plan tested ways to re-set the painter on PHerc Paris 4 from its public hand labels.

**What came out:** All three rules failed, on the depth profile: real ink peaked about 1 to 2 layers apart between halves. The Paris 4 comparison could not be run: its hand labels left 0 and 1 usable places per half, under the floor of 10.

**Numbers:**

- rules failing: **3 of 3**
- movement of the depth profile between halves, layers: **±1-2**
- usable faint letters and places from Paris 4 hand labels, per half: **0 / 0 and 1 / 1**

**Told with it:** Only 10 to 11 places per half, and the passes on dose and context are weak because their intervals are wider than the bands. The Paris 4 result says nothing about whether any method works.

**Take away:** No method for re-setting our painter to a new scroll was validated. Count usable labelled places before planning such a test.

**Programs:** [fe3host/host.py](programs/fe3host/host.py) (the label-free host rules); [fe3host/fit_rules.py](programs/fe3host/fit_rules.py) (fits and judges the rules); [fe3host/cells.py](programs/fe3host/cells.py) (builds the letter tables per half); [fe3host/methodB.py](programs/fe3host/methodB.py) (selects Paris 4 faint letters from labels); [fe3host/p4side.py](programs/fe3host/p4side.py) (checks Paris 4 layer orientation)

---

<a id="surface-pick-bias-in-real-targets"></a>

## 2.38 Our real-ink depth targets were inflated by selection

*Measuring tool · 21 December 2026 · worked · first look*

**We asked:** We wanted to know whether the measured real-ink depth profile is biased because the same bare sites both chose the surface layer and served as the divisor.

**What we did:** On Paris 4 letters we scored an extra bare site that no measurement had used, which should read zero, under the old recipe and under one where the surface is picked from sites other than the divisor.

**What came out:** Under the old recipe the unused bare site read +.052 and +.053 one layer below the surface (should be 0), so bias was confirmed on both halves; the ink row fell from .080 and .066 to .040 and .038. The new recipe passed its control on one half and failed it on the other (+.016, bar .014).

**Numbers:**

- unused bare site under the old recipe, first half: **+.052** [.030, .075]
- ink row, old recipe, first half: **+.080** [.057, .103]
- ink row, new recipe, first half: **+.040** [.018, .062]
- new recipe control on the second half: **FAIL (+.016, +.017)** bar .014

**Told with it:** A second program had not yet checked the page. Both halves are Paris 4, the two surface picks agree on only about half the letters, and the unbiased peak height is not known. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** If the data that pick a surface layer also normalise the signal, a fake peak appears at that layer. Keep a bare site unused as a control.

**Programs:** [fe3host/disjoint.py](programs/fe3host/disjoint.py) (compares old and disjoint surface-pick recipes with a held-out site)
