# 2. The hunt for differences

17 to 21 December 2026. Painted ink and real ink were held side by side: brightness, depth, texture, edges, and what a reader answers to each.

| | Test | Kind | Outcome |
|---|---|---|---|
| 2.1 | [What readers see: moved real letters versus painted](#readers-moved-real-vs-painted-letters) | what readers see | test was faulty |
| 2.2 | [Painter version FE3 against real ink, by readers](#readers-score-painter-as-share-of-real) | what readers see | worked in part |
| 2.3 | [Which property of real ink do readers use?](#which-ink-property-readers-use) | what readers see | not shown |
| 2.4 | [The real-ink yardstick failed its own placebo](#real-ink-reference-fails-placebo) | measuring tool | did not work |
| 2.5 | [Does real faint ink change fine papyrus texture?](#real-faint-ink-fine-texture) | what ink does | worked in part |
| 2.6 | [Readers: smooth texture and a brightness layer](#smooth-ink-layer-and-texture-on-readers) | what readers see | worked in part |
| 2.7 | [Painting real ink's measured brightness and texture profile](#measured-profile-paint-mr-gates) | calculated ink | worked in part |
| 2.8 | [Does ink that follows surface bumps look realer?](#paint-following-surface-bumps) | calculated ink | did not work |
| 2.9 | [Basic checks of painted training letters against real](#painted-training-letters-versus-real-basics) | measuring tool | worked |
| 2.10 | [A difference table for painter version FE3](#difference-table-painter-fe3) | measuring tool | worked in part |
| 2.11 | [Where real faint ink sits in depth](#depth-of-real-ink-and-surface-estimate) | what ink does | not shown |
| 2.12 | [Is real faint ink smoother than its brightness?](#texture-profile-by-depth-gapfill) | what ink does | worked in part |
| 2.13 | [Can paint settings carry to unseen papyrus?](#paint-target-rule-across-places) | calculated ink | did not work |
| 2.14 | [Our real-ink depth targets were inflated by selection](#surface-pick-bias-in-real-targets) | measuring tool | worked |
| 2.15 | [A test bench for whether painted ink teaches](#bench-reproduces-painted-ink-teaching) | teaching test | worked |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="readers-moved-real-vs-painted-letters"></a>

## 2.1 What readers see: moved real letters versus painted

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

<a id="readers-score-painter-as-share-of-real"></a>

## 2.2 Painter version FE3 against real ink, by readers

*What readers see · 19 December 2026 · worked in part · withdrawn*

**We asked:** We wanted to know how strongly frozen real-ink readers respond to our painter (version FE3) compared with a real faint letter, and whether more strength or another depth fixes the gap.

**What we did:** The paint's rise in the eight readers' mean score was divided by the rise from a pasted real letter minus a pasted bare patch (1 means as strong as real). We then repainted with the depth window moved, with 1.5 times the level, and re-aimed at the surface estimated under each letter.

**What came out:** FE3 read .30 [.17, .56] of real on 275 hosts in 33 places. Level x1.5 read .54 [.32, 1.04] and beat FE3; moving the window deeper read .12 [.04, .27]; re-aiming under the letter changed the share by -.028 [-.118, +.079], not shown.

**Numbers:**

- FE3 response as a share of real (later suspended): **0.30** [0.17, 0.56]
- gain in share from 1.5 times the paint level: **+.24** [+.14, +.48]
- share with the depth window moved deeper: **.12** [.04, .27]
- change in share from re-aiming at the surface under the letter: **−.028** [−.118, +.079]

**Told with it:** The absolute shares and every "weaker than real" statement were suspended the same morning, because the reference failed a placebo. Only the differences between paint versions stand, and they cover place sampling with the readers held fixed.

**Take away:** Against frozen readers, paint level mattered and our guesses about depth alignment did not close the gap. Do not quote a paint-to-real ratio before the reference has passed a placebo.

**Later:** The absolute scale was suspended later on 19 December (the paste alone moved the readers 3.4 times as much as the reference).

**Programs:** [readereye/readereye2.py](programs/readereye/readereye2.py) (paints the variants and scores them with the eight readers); [readereye/d1_lines.py](programs/readereye/d1_lines.py) (strength and depth-window lines); [readereye/d9_lines.py](programs/readereye/d9_lines.py) (re-aiming at the surface under each letter); [readereye/r2_lines.py](programs/readereye/r2_lines.py) (FE3 share of real ink)

---

<a id="which-ink-property-readers-use"></a>

## 2.3 Which property of real ink do readers use?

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

## 2.4 The real-ink yardstick failed its own placebo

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

<a id="real-faint-ink-fine-texture"></a>

## 2.5 Does real faint ink change fine papyrus texture?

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

## 2.6 Readers: smooth texture and a brightness layer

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

## 2.7 Painting real ink's measured brightness and texture profile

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

## 2.8 Does ink that follows surface bumps look realer?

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

## 2.9 Basic checks of painted training letters against real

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

<a id="difference-table-painter-fe3"></a>

## 2.10 A difference table for painter version FE3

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

<a id="depth-of-real-ink-and-surface-estimate"></a>

## 2.11 Where real faint ink sits in depth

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

## 2.12 Is real faint ink smoother than its brightness?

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

<a id="paint-target-rule-across-places"></a>

## 2.13 Can paint settings carry to unseen papyrus?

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

## 2.14 Our real-ink depth targets were inflated by selection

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

---

<a id="bench-reproduces-painted-ink-teaching"></a>

## 2.15 A test bench for whether painted ink teaches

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
