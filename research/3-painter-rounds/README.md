# 3. The painter rounds on Paris 4

19 to 22 December 2026. Painter FE3 was tested on papyrus of Paris 4, half against half: does it teach, how much of it, how bright, how varied, with which one change?

**Part of Paris 4 was closed for a later test, and some of our tests after 21 December touched it by mistake.** Where it was counted, the share stands with the test.

| | Test | Kind | Outcome |
|---|---|---|---|
| 3.1 | [Painted letters teach a reader a little](#paint-teaches-faint-marks) | teaching test | worked in part |
| 3.2 | [Real letters teach far more than paint](#real-letters-beat-paint) | teaching test | worked |
| 3.3 | [More paint helps, then stops](#paint-dose-curve) | teaching test | worked in part |
| 3.4 | [Paint on top of 40 real letters](#paint-and-real-letters-together) | teaching test | not shown |
| 3.5 | [Ink pooled in fibre gaps teaches less](#ink-pooling-in-fibre-gaps) | teaching test | did not work |
| 3.6 | [Painted neighbour ink around each letter](#ring-of-ink-around-letters) | teaching test | not shown |
| 3.7 | [Tuning how bright each painted letter is](#brightness-dial-for-paint) | calculated ink | not shown |
| 3.8 | [A Paris 4 test bench for painted ink](#paris4-test-places) | measuring tool | worked |
| 3.9 | [Painted letter outlines repeat far too often](#painted-letter-outlines-repeat) | what ink does | worked |
| 3.10 | [A more varied painter taught no better](#more-varied-painter-teaching) | teaching test | not shown |
| 3.11 | [New painter dials: warp, depth, strength, texture](#extra-painter-dials-v3) | calculated ink | did not work |
| 3.12 | [Can a classifier tell painted from real ink?](#painted-against-real-discrimination) | measuring tool | worked |
| 3.13 | [What the scanner does to thin ink](#scanner-physics-for-thin-ink) | what ink does | not shown |
| 3.14 | [Clear real ink has finer grain than paint](#clear-ink-has-fine-grain) | what ink does | worked in part |
| 3.15 | [A quick screen for paints ranked backwards](#fast-screen-for-paints) | measuring tool | did not work |
| 3.16 | [Painter versions that change one thing](#one-change-painter-rounds) | calculated ink | not shown |
| 3.17 | [Whole pages of letters with the look of clear ink](#whole-letter-pages-and-clear-ink-look) | calculated ink | not shown |
| 3.18 | [Brightness targets for painting on PHerc 0211](#painting-targets-for-0211) | calculated ink | built, never tested |
| 3.19 | [The same paint test with the halves exchanged](#the-mirror-test-kit) | measuring tool | built, never tested |
| 3.20 | [Measuring faint ink strength without any labels](#ink-strength-without-labels) | measuring tool | not shown |
| 3.21 | [Thirty thousand made-up Greek stroke pieces](#made-up-greek-strokes) | calculated ink | built, never tested |
| 3.22 | [Paint with the look of clear ink taught better](#letters-with-the-look-of-clear-ink) | teaching test | worked |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="paint-teaches-faint-marks"></a>

## 3.1 Painted letters teach a reader a little

*Teaching test · 19 to 21 December 2026 · worked in part · counted once*

**We asked:** Does calculated ink painted on bare papyrus teach a small reader to find ink on a scroll, with no real letter of that scroll in its training?

**What we did:** A small reader was trained on real ink of other scrolls, with and without painted letters (an older painter, four times the base amount of paint) on Paris 4 papyrus. Both were scored on real Paris 4 faint marks that neither had trained on.

**What came out:** The reader with paint was ahead by +.0356 [+.0158, +.0554] on one half of the test papyrus and by +.0463 [+.0182, +.0744] on the other. No gain would read 0. Real letters of Paris 4 gained several times as much.

**Numbers:**

- gain from paint, faint marks: **+.0356** [+.0158, +.0554]
- gain on the other half, which was used to choose: **+.0463** [+.0182, +.0744]
- the second half-result for another paint (four times), same test: **+.043** [.019, .067]

**Told with it:** Scored on faint marks only, which were later found to be only weakly tied to the lines of writing. The score is a small reader's output on a marked letter against bare spots in the same window; a mark is called faint or clear by the strength a public ink model gave it, and that model also made all labels.

**Take away:** Calculated ink can teach a reader something on a new scroll, but in our tests far less than a few real letters did.

**Later:** On 372 clear letters the same painter against no paint read +.061 [-.097, +.219], too wide to decide, and both readers had been trained with misaligned labels. About three in ten of these 372 letters touch papyrus we had closed, by mistake.

---

<a id="real-letters-beat-paint"></a>

## 3.2 Real letters teach far more than paint

*Teaching test · 19 to 21 December 2026 · worked · counted once*

**We asked:** How much does a reader gain from real letters of the scroll itself, compared with painted letters?

**What we did:** The same small reader as in the paint test was trained with the real letters of one half of Paris 4 added, and scored on faint marks of the other half. A quarter of those letters was tried as well, and it was compared with four-fold paint.

**What came out:** Real letters gained +.1445 [+.1280, +.1613] and a quarter of them +.1198, three to four times the best paint's gain. Real letters stayed ahead of four-fold paint by .100 [.075, .125].

**Numbers:**

- gain from real letters: **+.1445** [+.1280, +.1613]
- real letters minus four-fold paint: **+.100** [.075, .125]

**Told with it:** Faint marks only. The two trainings were not alike in batch layout and in how much bare papyrus was labelled, so part of the gap may not be about how the ink looks. The score is a small reader's output on a marked letter against bare spots in the same window; a mark is called faint or clear by the strength a public ink model gave it, and that model also made all labels.

**Take away:** If any real letters of the target scroll exist, they are worth much more than painted ones.

---

<a id="paint-dose-curve"></a>

## 3.3 More paint helps, then stops

*Teaching test · 21 December 2026 · worked in part · counted once*

**We asked:** Does painting more letters (1x, 2x, 4x, 8x) keep making the reader better?

**What we did:** The same painter and reader were trained at several paint amounts with the same number of training steps; the batch grew with the paint. The runs at 1x, 4x and 8x were then compared to find out why 8x scored below 4x.

**What came out:** From 1x to 4x the faint-mark score rose by +.022 per doubling (97.5 % [.009, .036]) with one painter; 8x minus 4x was -.024 [-.045, -.002] and hung on one seed. At 8x the share of real letters in the batch had fallen from 25 to 15 %, so the drop is not explained.

**Numbers:**

- gain per doubling of paint, 1x to 4x: **+.022** 97.5 % [.009, .036]
- 8x minus 4x: **-.024** [-.045, -.002]
- real letters' share of a batch at 1x, 4x, 8x: **50 %, 25 %, 15 %**
- painted letters on clear letters: none, 1x, 4x, 8x, real letters: **no Paris 4 letters .544, 1x .531, 4x .590, 8x .581, real .973** 4x [.519, .648]

**Told with it:** Read on faint marks; the 231 clear letters had too little power. The other half showed +.013 [-.005, .031] for 4x against 1x. All amounts reused at most 997 donor outlines.

**Take away:** Hold the share of real letters fixed when you raise the amount of synthetic data, or the dose curve can't be read.

**Later:** '8x is worse than 4x' was later put on our list of things not to say: it was read on faint marks while the real share fell.

---

<a id="paint-and-real-letters-together"></a>

## 3.4 Paint on top of 40 real letters

*Teaching test · 20 December 2026 · not shown · counted once*

**We asked:** Do painted letters and a few real letters of the scroll add up?

**What we did:** A small reader was trained with 40 real Paris 4 letters, with and without painted letters on top, and scored on faint marks. A version with brightness-tuned paint was tried too.

**What came out:** No gain was shown: +.0061 [-.0156, +.0278] for the paint and -.0117 [-.0249, +.0014] for the tuned paint, against 0 for no effect.

**Numbers:**

- paint added to 40 real letters: **+.0061** [-.0156, +.0278]
- tuned paint added: **-.0117** [-.0249, +.0014]

**Told with it:** Faint marks only; the tuned-paint result changed with the training seed.

**Take away:** Don't assume synthetic ink still helps once some real letters are available; measure it.

---

<a id="ink-pooling-in-fibre-gaps"></a>

## 3.5 Ink pooled in fibre gaps teaches less

*Teaching test · 21 to 22 December 2026 · did not work · first look*

**We asked:** Does paint teach better if the ink collects in the papyrus's fine dark gaps?

**What we did:** One change against the standard four-fold painter: the ink was moved into the papyrus's fine gaps, with the same amount of ink per layer. A short fine-tuning test scored it on real Paris 4 letters against the standard paint.

**What came out:** On 370 clear letters it read below the standard paint, -.0562 [-.1037, -.0087]; on faint marks -.0116 [-.0344, +.0112], not shown. No difference would read 0.

**Numbers:**

- clear letters, fibre-gap paint minus standard paint: **-.0562** [-.1037, -.0087]
- faint marks: **-.0116** [-.0344, +.0112]
- papyrus fine contrast left under the ink, against bare: **r4fibre .80, standard 1.07**

**Told with it:** A short, uncalibrated test of one paint on one half. The paint also moved from following bright fibres to filling dark gaps, so which change hurt is not known. Some 12 of 100 of its letters touch papyrus we had closed, by mistake.

**Take away:** Do not flatten the papyrus's fine texture under synthetic ink without testing; it may cost the reader something.

**Programs:** [loop_r4/bold/dv.py](programs/loop_r4/bold/dv.py) (painter with the fibre-gap dial); [loop_r4/mkver.py](programs/loop_r4/mkver.py) (writes the version settings); [loop_r4/mk_tsv.py](programs/loop_r4/mk_tsv.py) (writes the candidate list)

---

<a id="ring-of-ink-around-letters"></a>

## 3.6 Painted neighbour ink around each letter

*Teaching test · 19 to 21 December 2026 · not shown · counted once*

**We asked:** Real letters have other ink close by; does a painted letter teach more if painted neighbours surround it?

**What we did:** Neighbour letters were painted around each painted letter at two rates: one matching the ring of ink round 40 sample letters (0.450) and one matching the typical letter (0.306). The builds were checked (crop audits, identity with the old trainer when switched off) and then trained at 1x paint.

**What came out:** Both build targets were met within 0.03 (0.468 and 0.320). In training, more ink nearby showed no difference: -.007 [-.035, .021] and -.027 [-.055, .002] (97.5 %), against 0 for no effect. Without neighbours the painted ring share was 0.089.

**Numbers:**

- ring of ink, unchanged painter: **0.089** [0.077, 0.102]
- ring of ink reached with typical-letter neighbours: **0.320** [0.304, 0.337]
- training effect of more ink nearby: **-.007 and -.027** [-.035, .021] and [-.055, .002], 97.5 %
- same test as listed in the history table: **-.0268 and -.0071** [-.0554, +.0018] and [-.0354, +.0212]

**Told with it:** Faint marks, 1x paint only. The ring measure counts painted neighbours by construction; that a labelling model would see them as real neighbouring ink is not shown. The history table's pair is taken to be the same two trainings because the values agree.

**Take away:** Matching a statistic of real letters in the synthetic data does not by itself make a better reader.

**Programs:** [c6/c6dial.py](programs/c6/c6dial.py) (paints neighbour letters around each letter); [c6/train3c6.py](programs/c6/train3c6.py) (trainer with the neighbour dial); [c6/audit_c6.py](programs/c6/audit_c6.py) (audits crops and measures the ink ring); [c6/d_cmp.py](programs/c6/d_cmp.py) (checks switched-off trainer equals the old one)

---

<a id="brightness-dial-for-paint"></a>

## 3.7 Tuning how bright each painted letter is

*Calculated ink · 19 to 21 December 2026 · not shown · counted once*

**We asked:** Can the brightness and strength of painted letters be set letter by letter to match targets, and does tuned paint teach better?

**What we did:** A dial multiplies each painted letter's strength by a drawn factor (constant, band, log-uniform or measured values) without editing the frozen painter; switched to 1 it gives byte-identical batches. A variant using outlines from the other half of Paris 4 was built and gated too.

**What came out:** The dial passed its identity test. The outline variant failed its strength-quartile gate (-7.5 % against a 5 % limit) and was not run. Tuned against untuned paint in training gave +.015 [-.003, .033] (97.5 %), no difference shown.

**Numbers:**

- lower strength quartile of the outline variant against reference: **-7.5 %** limit 5 %
- tuned minus untuned paint, teaching: **+.015** 97.5 % [-.003, .033]
- switched-off dial gives identical batches: **200 batches, every slot**

**Told with it:** Faint marks only. The page with the training result does not say how the tuned brightness was chosen in detail.

**Take away:** Make every new dial reproduce the old painter exactly when off; then a difference in results belongs to the dial.

**Later:** On 21 December the measured real depth and strength values behind such targets were withdrawn: bare papyrus gave about +.05 where 0 was due.

**Programs:** [p4tune/dial_bright.py](programs/p4tune/dial_bright.py) (per-letter brightness dial, wraps the frozen painter); [p4tune/check_bright.py](programs/p4tune/check_bright.py) (identity and behaviour checks of the dial); [p4tune/c6s.py](programs/p4tune/c6s.py) (paints with outlines from the other half); [p4tune/bands_audit.py](programs/p4tune/bands_audit.py) (audits brightness bands on dry draws)

---

<a id="paris4-test-places"></a>

## 3.8 A Paris 4 test bench for painted ink

*Measuring tool · 19 to 20 December 2026 · worked · counted once*

**We asked:** Can we get enough independent places with faint letters on Paris 4 to tell whether a paint teaches?

**What we did:** Public Paris 4 segments were aligned, resampled from the fine scan to about 9 um, labelled by a public ink model and split into two halves, with opposite-half windows that lie close in 3D dropped. A matching training kit for the mirrored direction was built from the other half.

**What came out:** 323 test places with 3,184 faint letters resulted (162 places and 1,642 letters in one half, 161 and 1,542 in the other). A first count with incomplete CT had given 109 places.

**Numbers:**

- faint test places and letters: **323 places, 3,184 letters**
- places mostly outside hand labels: **296 of 323**
- pieces of papyrus the scored places lie in: **79 places in 8 pieces**

**Told with it:** The letters are a public model's output, mostly outside hand labels. Places are not fully independent: intervals may be wider than printed.

**Take away:** Count independent places and pieces of papyrus, not letters, before trusting an interval.

**Later:** The faint marks of this bench were later found to be only weakly tied to the lines of writing.

**Programs:** [p4build/p4_align.py](programs/p4build/p4_align.py) (aligns public segments); [p4build/p4_resample.py](programs/p4build/p4_resample.py) (resamples the fine scan to reader resolution); [p4build/p4_teacher.py](programs/p4build/p4_teacher.py) (makes the model labels); [p4build/p4_count.py](programs/p4build/p4_count.py) (counts test places and letters); [p4build/p4_proximity.py](programs/p4build/p4_proximity.py) (drops windows near the other half in 3D)

---

<a id="painted-letter-outlines-repeat"></a>

## 3.9 Painted letter outlines repeat far too often

*What ink does · 20 December 2026 · worked · counted once*

**We asked:** Are painted letters as varied as real letters?

**What we did:** 2,400 painted letters from the current painter were compared with real Paris 4 faint letters on shape, size, stroke width and papyrus, using bands built from real letters first, with null and planted controls.

**What came out:** In samples of 400, 49 % [44, 55] of painted letters had a near-copy (shape distance under 0.10) against 5 to 6 % of real ones, with only 297 distinct outlines. Counting each outline once, painted matched real (0.062 against 0.053 to 0.060). The median painted letter was also 10 to 19 % smaller and thinner.

**Numbers:**

- share of letters with a near-copy, painted against real: **0.49 against 0.053 and 0.060** painted [0.44, 0.55]
- distinct outlines among 400: **297** [285, 310]
- donor outlines re-used by every run: **769**

**Told with it:** No reader was involved: this measures the data, not whether repetition hurts training. Spreads of depth and edge could not be measured per letter.

**Take away:** Check how often your generator repeats a shape; a small donor pool is used up quickly.

**Later:** A more varied painter was then built and trained, and showed no difference in teaching.

**Programs:** [variety/variety.py](programs/variety/variety.py) (measures spread and near-copies, painted against real); [variety/cmp_bands.py](programs/variety/cmp_bands.py) (checks the rebuilt bands equal the filed ones); [variety/recon.py](programs/variety/recon.py) (audits which donor outlines are drawn)

---

<a id="more-varied-painter-teaching"></a>

## 3.10 A more varied painter taught no better

*Teaching test · 20 to 21 December 2026 · not shown · counted once*

**We asked:** Does a painter with many more outlines, sizes and papyrus spots teach a reader better?

**What we did:** Outlines were drawn from all usable donor pieces by real letters' size classes, with random scale, turn and stroke width and new papyrus spots; strengths and everything else were kept. The setting was picked on calibration draws, checked on fresh draws, and trained against the standard painter.

**What came out:** Two trainings showed no difference: -.004 [-.028, .021] and -.004 [-.019, .011], where 0 means no effect. One shape measure (median distance to the nearest neighbour) still differed materially from real letters.

**Numbers:**

- teaching difference, varied against standard paint: **-.004 and -.004** [-.028, .021] and [-.019, .011]
- near-copy and neighbour distance state of the frozen setting: **NN median MATERIAL**

**Told with it:** Scored on faint marks only. The varied painter still cut its outlines from the same donor scrolls as before.

**Take away:** Fixing a clear difference between synthetic and real data may change nothing measurable in the reader.

**Later:** 'More varied paint is no better' was later put on our list of things not to say, because it was read on faint marks.

**Programs:** [diverse/dv.py](programs/diverse/dv.py) (wraps the painter with shape and spot dials); [diverse/calib_pick.py](programs/diverse/calib_pick.py) (picks a setting from calibration grades); [diverse/dv_grade.py](programs/diverse/dv_grade.py) (grades painted letters against real); [diverse/dv_run.py](programs/diverse/dv_run.py) (trainer for the varied painter); [diverse/geo.py](programs/diverse/geo.py) (picks shape dials from geometry only)

---

<a id="extra-painter-dials-v3"></a>

## 3.11 New painter dials: warp, depth, strength, texture

*Calculated ink · 21 December 2026 · did not work · first look*

**We asked:** Can further dials move painted letters into real letters' measured ranges without breaking other properties?

**What we did:** Dials for outline warping, a donor trim, depth gain, strength spread, halo, polarity, scanner filter and damage texture were added, each identical to the old painter when off, and graded one change at a time and in combinations. A later version kept only the outline changes.

**What came out:** No new version met the filed rule. The combination moved near-copies, neighbour distance and one grey row into real's range, but was chosen after seeing grades; the outline-only version passed on one half of Paris 4 and failed on the other.

**Numbers:**

- median nearest-neighbour shape distance, old to new, half A: **0.1775 to 0.1620** real .159
- outline-only version verdict: **passes side A, fails side B**
- combined version verdict: **rule not met**

**Told with it:** Reader-free grades only; none of these versions was trained. A test of where real ink sits in depth, needed for the next version, was not shown. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** When you choose a combination after seeing grades, only fresh draws count as evidence.

**Later:** Another test found the combined version much easier to tell from real letters than the old painter.

**Programs:** [diverse_v3/dv.py](programs/diverse_v3/dv.py) (painter with all the extra dials); [diverse_v3/dv_grade.py](programs/diverse_v3/dv_grade.py) (grades painted letters against real); [diverse_v3/nd_table.py](programs/diverse_v3/nd_table.py) (before and after table against the old painter); [diverse_v3/calib_pick.py](programs/diverse_v3/calib_pick.py) (picks a setting from calibration grades); [diverse_v3/dv_run.py](programs/diverse_v3/dv_run.py) (trainer wrapper)

---

<a id="painted-against-real-discrimination"></a>

## 3.12 Can a classifier tell painted from real ink?

*Measuring tool · 21 December 2026 · worked · first look*

**We asked:** Which measurable differences separate painted faint letters from real ones?

**What we did:** 1,269 real faint Paris 4 letters and 2,758 painted views on bare parts of the same windows were cut as 3D crops; classifiers on 104 hand-made features and a small network were trained by window, with real-against-real and planted-signal controls.

**What came out:** Painted and real separated at AUC 0.674 [0.653, 0.692], where 0.5 is guessing; outline shape alone gave 0.676, and without shape features 0.615 remained. The later combined painter was easier to tell apart: 0.791.

**Numbers:**

- AUC, painted against real, hand-made features: **0.674** [0.653, 0.692]
- AUC from shape and size features only: **0.676**
- AUC for the later combined painter: **0.791**

**Told with it:** One half of Paris 4. A real outline is a model's blob and a painted one a rendered piece, so part of the shape difference comes from that. Depth and strength were not resolved. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Put a real-against-real control and a planted signal beside any 'can it tell them apart' test.

**Programs:** [inkphys/crops.py](programs/inkphys/crops.py) (cuts matching real and painted 3D crops); [inkphys/diff2.py](programs/inkphys/diff2.py) (features and classifiers, painted against real); [inkphys/simil.py](programs/inkphys/simil.py) (shape similarity and near-copy shares); [inkphys/framecheck.py](programs/inkphys/framecheck.py) (checks the depth reference frames)

---

<a id="scanner-physics-for-thin-ink"></a>

## 3.13 What the scanner does to thin ink

*What ink does · 20 to 21 December 2026 · not shown · withdrawn*

**We asked:** What do the scans' phase retrieval and sharpening predict that a thin ink layer should look like?

**What we did:** The transfer function of each scan protocol was computed from its metadata (energy, distance, phase-retrieval and unsharp settings), with an assumed detector blur, and compared with the profile of the bare papyrus surface step.

**What came out:** The computed chain sharpens (gain up to 3.7x for the protocol used on PHerc 0211, 0139 and 0814), but the detector blur and contrast ratio could not be fixed from the surface step. The comparison with real ink rows was later voided.

**Numbers:**

- net gain of the reconstruction chain, assumed blur: **up to 3.7x**
- half-amplitude period of phase retrieval, 0211-type scan: **203 µm**
- state of the real rows compared against: **withdrawn**

**Told with it:** Only the transfer functions and bare-papyrus step measurements stand. Detector blur is not in the metadata and was assumed.

**Take away:** Check the 'real' measurement on bare papyrus before fitting physics to it.

**Later:** The real depth, strength and edge rows it compared with were withdrawn the same night.

**Programs:** [inkphys/tf.py](programs/inkphys/tf.py) (computes each scan's transfer function); [inkphys/predict.py](programs/inkphys/predict.py) (predicts profiles of thin ink); [inkphys/surfstep.py](programs/inkphys/surfstep.py) (measures the bare papyrus surface step); [inkphys/nps.py](programs/inkphys/nps.py) (noise spectra of the scans); [inkphys/inkphys_sf2.py](programs/inkphys/inkphys_sf2.py) (scanner-filter hook for the painter)

---

<a id="clear-ink-has-fine-grain"></a>

## 3.14 Clear real ink has finer grain than paint

*What ink does · 21 December 2026 · worked in part · first look*

**We asked:** Over a week of labs, which measured difference between real and painted ink looked firmest and most useful?

**What we did:** All earlier evidence was collected into one table, each property with what frozen readers and trainings had shown. Its newest entry compared fine detail (finer than 2 px) in 1,206 patches of clear Paris 4 letters with the bare papyrus beside them.

**What came out:** Clear ink had +17 % [14, 20] more fine detail than bare papyrus; the current paint added about 3 %. It is not shown that this pattern teaches a reader, and the model that picked the letters may favour grainy spots.

**Numbers:**

- extra fine detail in clear real ink: **+17 %** [14, 20]
- patches and places measured: **1,206 patches at 166 places**
- fast frozen-feature screen against known training orders: **18 of 28 wrong**

**Told with it:** A first number from one scroll, CT only, no reader; the letters were chosen by the same model that makes the labels. What frozen readers like had not predicted what teaches. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Look at the fine texture of real ink, not only its brightness, and then prove by training that it matters.

**Programs:** [synth/mk_sources.py](programs/synth/mk_sources.py) (lists the source files of the evidence table)

---

<a id="fast-screen-for-paints"></a>

## 3.15 A quick screen for paints ranked backwards

*Measuring tool · 21 December 2026 · did not work · counted once*

**We asked:** Can a new last layer on frozen readers rank painters as well as full trainings, in minutes?

**What we did:** One new output layer was fitted on frozen features of finished readers with each painter's batches, and its ranking was compared with 28 pairwise orders already settled by full trainings, under rules fixed beforehand.

**What came out:** It put 18 of the 28 orders the wrong way round, where one was allowed; its differences between paints spread by .0015 against .042 in the full test. It was retired.

**Numbers:**

- known orders it got wrong: **18 of 28**
- spread between paints, screen against full test: **.0015 against .042**

**Told with it:** One screen design on three readers. A sign bug in one noise check was found and did not change the verdict.

**Take away:** Calibrate any cheap proxy against orders you already know before letting it choose.

**Programs:** [fasteval/probe.py](programs/fasteval/probe.py) (fits the last layer and reads the screen); [fasteval/rank.py](programs/fasteval/rank.py) (ranking step, not to be used); [fasteval/audit_known.py](programs/fasteval/audit_known.py) (checks the screen with a planted signal); [fasteval/label_diffs.py](programs/fasteval/label_diffs.py) (compares rebuilt batches with training logs)

---

<a id="one-change-painter-rounds"></a>

## 3.16 Painter versions that change one thing

*Calculated ink · 21 December 2026 · not shown · first look*

**We asked:** Which single change to the painter would make it teach better?

**What we did:** Versions of the standard painter were built with one change each: ink one or two layers deeper, depth jitter, evened strengths, hosts on PHerc 0211 bare papyrus, wider strokes, sunken papyrus under the ink, ink over 8 layers, and three upper or lower bounds using real ink patches. Each equals the old painter when its dial is off.

**What came out:** Four rounds of such versions were built and passed our checks of the paint. Most were never used in a lesson. For the few that were, no change is shown to help; the last round, with whole pages and a measured look, has its own record.

**Numbers:**

- changes filed for round 4: **six candidates**

**Told with it:** Short uncalibrated test with few seeds. The versions for PHerc 0211 papyrus were never painted for training; most others have no reader result here.

**Take away:** One change per version keeps results readable, but each needs enough seeds or it says nothing.

**Programs:** [loop_r4/dv.py](programs/loop_r4/dv.py) (painter with the single-change dials); [loop_r4/mk_donors.py](programs/loop_r4/mk_donors.py) (lists real donor patches for the bound versions); [loop_r4/dv_measure.py](programs/loop_r4/dv_measure.py) (measures what each version paints); [loop_r4/mkver.py](programs/loop_r4/mkver.py) (writes the version settings); [loop_r2/dv.py](programs/loop_r2/dv.py) (round 2 painter with depth shifts); [loop_r3/dv.py](programs/loop_r3/dv.py) (round 3 painter with 0211 hosts)

---

<a id="whole-letter-pages-and-clear-ink-look"></a>

## 3.17 Whole pages of letters with the look of clear ink

*Calculated ink · 21 to 22 December 2026 · not shown · first look*

**We asked:** Would whole written strokes, pens as wide as real ones and clear ink's fitted look teach better than pasted stroke pieces?

**What we did:** A generator drew pages of whole letters, new for every pair, with line pitch, letter height and pen width taken from each training half; a second version also fitted the ink's look to real clear ink. Variants that label bare papyrus as 'no ink', and further ones for the next round, were built and checked.

**What came out:** Near-copies fell from 97 to 99 % in the older painter to 16 to 18 % in the version with the measured look (real letters: 3 to 4 %). All ranked versions passed the paint check.

**Numbers:**

- near-copy share: reference, fitted-look version, real: **97 / 99 %, 16 / 18 %, 3 / 4 %**
- share of page ink the size check cannot see: **0.76 and 0.80 by half**
- state at handover: **nothing trained or scored by the lab**

**Told with it:** The reference painter here used only 47 clear outlines, so its repetition is extreme. Letter forms are assumed. A paint check shows paint is there, not that it looks like ink. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Drawing new whole-letter pages is a way to stop outlines repeating.

**Later:** The version with the measured look then taught a strong reader better than our older paint; see "Letters with the look of clear ink".

**Programs:** [loop_r5/present_r5.py](programs/loop_r5/present_r5.py) (checks the paint is visible on each version); [loop_r5/ink_match.py](programs/loop_r5/ink_match.py) (applies the look fitted to real clear ink); [loop_r5/clearink.py](programs/loop_r5/clearink.py) (clear-ink letter list); [loop_r5/dv.py](programs/loop_r5/dv.py) (painter with page and look dials); [round6/crops6.py](programs/round6/crops6.py) (cuts test crops for the next versions); [round6/dose.py](programs/round6/dose.py) (compares ink amount between versions)

---

<a id="painting-targets-for-0211"></a>

## 3.18 Brightness targets for painting on PHerc 0211

*Calculated ink · 19 December 2026 · built, never tested · first look*

**We asked:** Can the brightness of painted ink be set from PHerc 0211's own papyrus, without using held-out areas?

**What we did:** With all protected areas blanked first, two candidate targets were prepared and sealed: one from an inverted-grey method on windows, one from a reader's pseudo-letters. Checks on layer step, surface position and direction used no letters. Nothing was painted or trained with them.

**What came out:** Only 17 windows in 5 independent places were usable for the first, and 9 pseudo-letters in one place for the second. All three letter-free checks passed.

**Numbers:**

- windows and independent places for candidate A: **17 windows, 5 places**
- direction check: **+21.1** [+11.6, +35.8]

**Told with it:** Very little papyrus; the second candidate rests on one patch. The target values were kept sealed.

**Take away:** Keeping test areas blank can leave too little to tune on; count independent places first.

**Programs:** [tune0211/windows.py](programs/tune0211/windows.py) (picks windows outside protected areas); [tune0211/tune.py](programs/tune0211/tune.py) (computes the two candidate targets); [tune0211/packprof.py](programs/tune0211/packprof.py) (compares depth profiles with other scrolls); [tune0211/mkstores.py](programs/tune0211/mkstores.py) (builds the window stores)

---

<a id="the-mirror-test-kit"></a>

## 3.19 The same paint test with the halves exchanged

*Measuring tool · 19 to 20 December 2026 · built, never tested · first look*

**We asked:** Can our Paris 4 paint test be run the other way round, training on one half and scoring on the other, without leaking?

**What we did:** We built the mirror of the test bench: kit, host places for paint, letter sample, trainers for the real-letter and painted arms and the reading program, with the training and scoring halves exchanged. Each new trainer was run on the original split and compared batch by batch with the frozen original. Audits checked that no scoring window or letter entered any training list and that paint never lay on labelled ink.

**What came out:** Every identity check passed: the first 200 batches and losses were byte-equal. The crop audits and leak checks passed. Only 60-step dry runs were made and no real letter was scored; whether the paint reached its brightness targets on the new hosts was not measured.

**Numbers:**

- what an identity pass means: **200 batches and 200 losses byte-equal**
- training windows in the mirrored kit: **178 windows**
- letters in the mirrored read, and their places: **1,642 kept on 162 places**
- painted share of the ink in the mirrored paint arms (original: 8.42 %): **8.57 %**

**Told with it:** The page reports the building and its checks only; no score exists on it. The reading program covers only the first round's kinds of training.

**Take away:** When you swap training and test halves, first make the new trainer reproduce the old one byte for byte on the old split.

**Programs:** [p4mirror/mbuild.py](programs/p4mirror/mbuild.py) (plain build functions for the mirrored training sets); [p4mirror/mcell.py](programs/p4mirror/mcell.py) (the only constants that differ between the halves); [p4mirror/train3p4fm.py](programs/p4mirror/train3p4fm.py) (trainer for the painted arms); [p4mirror/hosts_p4m.py](programs/p4mirror/hosts_p4m.py) (picks bare host places for paint in the other half); [p4mirror/read_p4m.py](programs/p4mirror/read_p4m.py) (the mirrored reading program); [p4mirror/leak_check.py](programs/p4mirror/leak_check.py) (checks that no scoring window entered training); [p4mirror/audit_p4fm.py](programs/p4mirror/audit_p4fm.py) (audits the painted training crops)

---

<a id="ink-strength-without-labels"></a>

## 3.20 Measuring faint ink strength without any labels

*Measuring tool · 20 December 2026 · not shown · counted twice*

**We asked:** Can a scroll's typical faint-ink brightness, the paint's brightness setting, be found without any letter labels?

**What we did:** The reference was the value from all labelled faint letters of each half of Paris 4 (labels from a teacher model). Against it we set a label-free estimate fitted from image statistics, and two estimates built on letters found by a reader that had never learned from labels of this scroll. The pass bar was filed before any deciding measurement.

**What came out:** No label-free estimate passed. The reference was 0.0836 and 0.0853 on the two halves; the statistics estimate gave 0.1323 on the deciding half, above the reference's range. The reader marked 77 % of the papyrus as ink, over the 50 % limit, so its two estimates were left unresolved.

**Numbers:**

- reference value, all faint letters, half B: **0.0836** 95 % [0.0620, 0.1050]
- reference value, all faint letters, half A: **0.0853** 95 % [0.0631, 0.1082]
- label-free statistics estimate on half B: **0.1323**
- share of papyrus the reader marked as ink (the two halves): **77.2 % and 77.0 %** limit 50 %
- a 40-letter sample on 3 places against all letters, half B: **0.1319**

**Told with it:** Only a few estimators were tried, on one scroll, against labels made by a model and not by hand. A version of the reader with its threshold set in advance was suggested and not tried.

**Take away:** A few dozen letters from a few places can be far off the scroll's typical value: average over many places, and check any label-free shortcut against all of them.

**Programs:** [labelfree/lf.py](programs/labelfree/lf.py) (reference, estimates and the pass verdict); [labelfree/a_half.py](programs/labelfree/a_half.py) (label-free estimate from image statistics, per half)

---

<a id="made-up-greek-strokes"></a>

## 3.21 Thirty thousand made-up Greek stroke pieces

*Calculated ink · 21 December 2026 · built, never tested · counted once*

**We asked:** Can we draw endless new letter shapes for painting, without copying any real ink outline?

**What we did:** A program draws Greek letters as strokes in 262 random handwriting styles and wears them down into pieces; only the amount of wear was set from averages of real pieces of other scrolls. 30,000 were made. A sample was checked against real Paris 4 pieces for near twins, and a smoother second version was fitted and checked the same way.

**What came out:** The first version passed: 7.2 % and 6.7 % of its sampled pieces had a near twin among real Paris 4 pieces, against 10.9 % and 12.5 % for real pieces of the other half. The pieces are blobs and short strokes, not whole letters. The smoother version failed, because its round blobs were nearly identical to each other. No reader was trained on either.

**Numbers:**

- near twins among real pieces, half A: ours against real: **7.2 % against 10.9 %** difference -3.7 points [-5.5, -1.9]
- near twins among real pieces, half B: ours against real: **6.7 % against 12.5 %** difference -5.9 [-8.6, -3.3]
- near twins inside our own pieces as the sample grows: **about 25 % inside 8,000**
- round pieces with a near twin: smoother version against real: **73 % against 18 %**

**Told with it:** Only a sample was audited, the edges are more ragged than real ones, and the letter forms were not checked against a palaeographic catalogue. The audit's numbers had not been recounted by a second program. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Count near twins when you judge made shapes: ten averaged measures called the smoother version better and missed that it had lost its variety.

**Later:** A later round painted whole drawn pages from the same generator (not this bank of pieces); with the old look that was not shown to help a reader.

**Programs:** [script0211/gen.py](programs/script0211/gen.py) (draws Greek letters from strokes and wears them into pieces); [script0211/audit3.py](programs/script0211/audit3.py) (counts near copies and likeness against real pieces); [script0211/fit_v2.py](programs/script0211/fit_v2.py) (fits the wear settings of the second version); [script0211/merge.py](programs/script0211/merge.py) (joins the parts of the bank and counts exact repeats)

---

<a id="letters-with-the-look-of-clear-ink"></a>

## 3.22 Paint with the look of clear ink taught better

*Teaching test · 22 December 2026 · worked · counted twice on all 742 letters; the 379 once*

**We asked:** Which change to our paint makes made letters teach a reader better?

**What we did:** A strong public ink reader (argus3) was taught further on made letters painted on Paris 4 papyrus, and scored on clear real letters of both halves of that scroll, from four starting points. Three changes were each compared with our then current paint: letters on drawn pages with a look measured on real clear ink of the same scroll (taken from the half not being scored); letters on drawn pages with the current look; and bare papyrus labelled 'no ink' instead of left out.

**What came out:** The measured look won. On the 379 letters that lie clear of papyrus we had closed for a later test it gained +.087 [+.058, +.117] over the older paint, counted afterwards and once; on all 742 letters, as planned, +.086 [+.051, +.120]. Both halves of the scroll were positive, and 0 means no better. The unit is the reader's raw answer on a letter less its answer on bare papyrus beside it. Drawn pages with the old look were not shown to help, a look taken from PHerc 0139 gained nothing, and calling the bare papyrus of a painted window "no ink" made the lesson worse. On all windows, closed ones among them, and at the cut that keeps half of the clear letters' ink pixels, the reader called 21 to 22 % of bare papyrus ink, against 37 and 35 % before.

**Numbers:**

- gain on the 379 clear letters, counted afterwards: **+.087** [+.058, +.117]; halves +.105 / +.070
- gain of the measured look over the older paint: **+.0855** 96 % [+.0513, +.1197]; halves +.0940 / +.0771
- drawn pages with the old look, minus older paint: **+.0072** 96 % [-.0179, +.0324]
- bare papyrus called ink, side A: older paint: **0.373**
- bare papyrus called ink, side A: measured look: **0.207** difference -0.166 [-0.213, -0.119]
- bare papyrus called ink, measured look against older paint, both sides: **.207 against .373; .220 against .351**
- look from PHerc 0139 minus drawn pages with the old look: **-.0160** 95 % [-.0315, -.0004]
- bare papyrus of a painted window called 'no ink', 379 letters: **-.037** [-.060, -.013]

**Told with it:** Best of three on the same letters; only a fresh set could confirm it. One scroll, one scan, one teacher model, and labels that sat beside the ink for part of the teaching. The start values of the painter's settings had been chosen after looking at both halves. 363 of the 742 letters touch papyrus we had closed for a later test, by mistake.

**Take away:** Measuring what real clear ink does to the papyrus's own pattern gave the one paint change that clearly taught better. A look measured on one scroll did not carry that gain over to another.

**Programs:** [first_painters/loop/ft/r5/read_r5.py](programs/first_painters/loop/ft/r5/read_r5.py) (computes the verdict and ranges from the score files); [first_painters/loop/ft/r5/score5.py](programs/first_painters/loop/ft/r5/score5.py) (scores one half and one start on clear letters); [first_painters/loop/ft/r5/pod_ft5.py](programs/first_painters/loop/ft/r5/pod_ft5.py) (runs the short trainings on a rented graphics card); [first_painters/loop/ft/r5/mk_r5.py](programs/first_painters/loop/ft/r5/mk_r5.py) (builds the round's training and tracing programs); [first_painters/loop/ft/r5/false2.py](programs/first_painters/loop/ft/r5/false2.py) (checks how often the rule would cry better by chance); [loop_r5/ink_match.py](programs/loop_r5/ink_match.py) (applies the measured look to the host papyrus's own pattern)
