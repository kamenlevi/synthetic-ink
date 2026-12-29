# 4. Learned painters, the physics of ink, what readers see

21 to 27 December 2026. Painters that learn from real strokes, a calculated film seen through a model of the scanner, measurements on the finer scans, and what readers take for ink.

| | Test | Kind | Outcome |
|---|---|---|---|
| 4.1 | [Paint matching real ink's averages is not seen](#paint-matched-to-real-averages) | calculated ink | did not work |
| 4.2 | [Real ink cut into blocks, laid on new shapes](#real-ink-blocks-on-new-shapes) | mixed ink | worked in part |
| 4.3 | [First learned painter: its ink is not seen](#first-learned-painter) | learned painter | did not work |
| 4.4 | [A missing control; faint marks ignore the lines](#fine-pattern-clue-and-faint-marks) | measuring tool | test was faulty |
| 4.5 | [A stream of new painted strokes, not proven seen](#stream-of-new-painted-ink) | calculated ink | built, never tested |
| 4.6 | [A network that rebuilds a stroke as ink](#painter-that-refills-strokes) | learned painter | did not work |
| 4.7 | [Real 0139 strokes moved onto 0211 papyrus](#moved-0139-strokes-as-lessons) | mixed ink | built, never tested |
| 4.8 | [What painted ink must have for small readers](#what-a-painter-must-make) | what readers see | worked in part |
| 4.9 | [Real ink's finest detail differs between scrolls](#fine-detail-of-real-ink) | what ink does | worked |
| 4.10 | [What ink does to papyrus in finer scans](#ink-in-the-finer-scans) | what ink does | worked in part |
| 4.11 | [Calculated ink as a teacher for readers](#calculated-film-as-teacher) | teaching test | worked in part |
| 4.12 | [How a strong reader answers calculated ink](#what-the-strong-reader-hears) | what readers see | worked in part |
| 4.13 | [What readers see in real ink, and false ink](#what-small-and-strong-readers-see) | what readers see | worked in part |
| 4.14 | [Public ink labels lie beside the ink](#labels-beside-ink-on-0139) | measuring tool | worked |
| 4.15 | [Does ink loosen the surface from its fibres?](#loosened-surface-under-ink) | what ink does | worked in part |
| 4.16 | [Damaged bare papyrus passes for ink](#damaged-papyrus-taken-for-ink) | what readers see | built, never tested |
| 4.17 | [What a strong reader hears in real ink](#what-a-network-hears-in-real-ink) | what readers see | worked in part |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="paint-matched-to-real-averages"></a>

## 4.1 Paint matching real ink's averages is not seen

*Calculated ink · 21 to 22 December 2026 · did not work · counted once*

**We asked:** If painted ink has the average fine detail of real clear ink, do readers of real ink see it?

**What we did:** Painter version 9 was tuned on several hundred clear letters of Paris 4 so that the fine detail of the painted papyrus matches that of real ink, layer by layer. Three small readers of ours, taught on real ink from the other half of the places, then scored 200 painted and real letters. The score is how high the outline's pixels rank, minus the same outline on bare papyrus; guessing gives 0.

**What came out:** Real letters scored +.468 and version 9 +.008, with the same paint made from another bare spot at +.011. A strong public ink reader (argus3) saw version 9 at 11 % of a real letter.

**Numbers:**

- score of real letters: **+.468** [.441, .495]
- score of version 9: **+.008** [.003, .013]
- misfit over all properties, side A (chance alone 1): **1.89**
- argus3 on version 9, share of a real letter: **11 %** [9, 14]

**Told with it:** One scroll; the same letters chose the paint's settings. No training was done with this paint. argus3 had seen this scroll in its own training. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Matching the averages of real ink is not enough: the readers use something those averages do not hold.

**Programs:** [match/clearink.py](programs/match/clearink.py) (lays version 9's ink inside an outline on bare papyrus); [match/v9fn.py](programs/match/v9fn.py) (version 9 as one function); [match/glass.py](programs/match/glass.py) (scores painted and real letters with readers of real ink); [match/guards.py](programs/match/guards.py) (checks painted letters, including near copies)

---

<a id="real-ink-blocks-on-new-shapes"></a>

## 4.2 Real ink cut into blocks, laid on new shapes

*Mixed ink · 22 December 2026 · worked in part · counted once*

**We asked:** Is a new letter shape filled with small blocks of other letters' real ink seen like a real letter?

**What we did:** Real letters' outlines were filled with square blocks of real ink taken from about 16 other letters. Each had a twin filled the same way from bare papyrus. Three small readers of ours scored 80 Paris 4 letters; a second read used 80 other letters and also ink of PHerc 0139.

**What came out:** In the first read, 32 px blocks scored +.430 over their twin, 92 % of real letters (guessing 0). With 16 and 8 px blocks there was no word, because bare blocks scored by themselves. The second read gave no word for Paris 4 (its control failed) and 'unclear' for 0139's ink at 41 %.

**Numbers:**

- 32 px blocks over the bare twin, share of real letters: **92 %** [81, 104]
- bare 8 px twin scoring by itself: **+.315**
- 0139's ink in the second read: **+.176, share 41 %** [.145, .207], [33, 51]

**Told with it:** Only wide outlines of real letters; thin strokes and drawn outlines were not tried. The repeat gave no word, and these readers can be fooled by seams. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Real ink can be rearranged in pieces of about 32 px; with smaller pieces the cutting itself looks like ink to a reader.

**Later:** A later study on 120 other letters found 32 px pieces at 94 % of a moved letter's score.

**Programs:** [match/quilt.py](programs/match/quilt.py) (fills outlines with blocks of real ink or bare papyrus and scores); [match/quilt3.py](programs/match/quilt3.py) (second read, from stored block banks); [match/mkbank.py](programs/match/mkbank.py) (builds the banks of ink blocks)

---

<a id="first-learned-painter"></a>

## 4.3 First learned painter: its ink is not seen

*Learned painter · 21 December 2026 · did not work · counted once*

**We asked:** Does a painter that learned from real letters lay ink that readers of real ink see?

**What we did:** A small generator learned from faint Paris 4 letters and bare spots how to change bare papyrus inside an outline. It stretches the papyrus's own fine pattern and adds no pattern of its own. Three readers that never saw these letters scored 400 letters on 77 places.

**What came out:** Real letters scored .259 and the learned paint -.006, so at most about 3 % of the real effect (guessing 0). A real letter patch pasted onto bare paper scored 66 % of the real letter, so the test can see pasted ink.

**Numbers:**

- score of real letters: **.259** (.224 to .297)
- score of the learned paint: **-.006** (-.024 to .010)
- whole real patch pasted on bare paper, share of real: **66 %** 54 to 78

**Told with it:** One scroll, one side, one family of readers. The training letters were faint marks later found mostly not to follow the lines of writing. A paint that readers do not see might still teach; that was not tested. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A painter that only rescales the host papyrus did not reach the readers.

**Later:** A later test showed that the accompanying clue, that the fine pattern alone keeps 72 % of the score, lacked a control and cannot be used.

**Programs:** [learned/prep.py](programs/learned/prep.py) (cuts real faint letters and bare spots for training); [learned/train.py](programs/learned/train.py) (trains the generator, with a placebo variant); [learned/proof.py](programs/learned/proof.py) (checks the painter on held-out places); [learned/diag.py](programs/learned/diag.py) (pastes parts of a real letter onto bare paper)

---

<a id="fine-pattern-clue-and-faint-marks"></a>

## 4.4 A missing control; faint marks ignore the lines

*Measuring tool · 21 to 22 December 2026 · test was faulty · counted once*

**We asked:** Is the fine pattern of a faint labelled mark really ink, or papyrus?

**What we did:** We repeated a paste test with a negative control: the fine detail of another bare spot, with no ink, put in the same way. Separately, marks were counted on rows that should be lines of writing and on gaps between them, the lines being set from one side of a window and counted on the other.

**What came out:** The bare control already scored 70 % of what the letter's own fine part did (guessing 0 %), so the test gave no word. Faint marks were .74 as dense in gaps as on lines, clear marks .07; 1 would mean that marks ignore the lines.

**Numbers:**

- bare fine part, share of the letter's own: **70 %** 54 to 88
- clear pieces, density in gaps over lines: **.07** .04 to .12
- faint pieces, density in gaps over lines: **.74** .54 to .98

**Told with it:** The line count was filed after a first look, and with two corrections chosen afterwards its bar is no longer met. One scroll, one side, labels made by a model. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Any test that swaps or mixes fine detail needs a twin with the same operation and no ink. Do not learn what ink looks like from faint model labels.

**Programs:** [learned2/check.py](programs/learned2/check.py) (paste test with bare controls, and the line count); [learned2/lines2.py](programs/learned2/lines2.py) (stricter count of marks on lines and in gaps); [learned2/lines3.py](programs/learned2/lines3.py) (mark density by distance from clear ink)

---

<a id="stream-of-new-painted-ink"></a>

## 4.5 A stream of new painted strokes, not proven seen

*Calculated ink · 22 December 2026 · built, never tested · first look*

**We asked:** Can we make an endless supply of new painted ink patches, and how close are they to real ink?

**What we did:** One call takes an outline, a bare patch and a number and returns a painted patch, using painter version 9's formula on the processor or graphics card. Without any reader, we compared it with clear Paris 4 ink, and tried turning up the papyrus's own finest detail or adding new grain.

**What came out:** A simple comparison told paint from real ink in 70 % and 66 % of pairs on the two sides (50 % is guessing). Most painted letters resembled another one far more often than real letters do. No reader score was taken.

**Numbers:**

- pairs in which paint is told from real ink: **70 %, 66 %**
- painted letters that resemble another letter: **77 % (A), 71 % (B); real 1 % and 4.5 %**

**Told with it:** Report only. No sign that readers see this ink as ink, or that it teaches. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A new seed is not enough for new ink: each example needs a new outline and a new bare spot.

**Programs:** [learned3/ink.py](programs/learned3/ink.py) (outline, bare patch and seed in; painted patch out); [learned3/inkt.py](programs/learned3/inkt.py) (the same formula for whole batches in torch); [learned3/inkown.py](programs/learned3/inkown.py) (variant that turns up the papyrus's own fine detail); [learned3/fibre.py](programs/learned3/fibre.py) (asks whether fine detail follows the fibres)

---

<a id="painter-that-refills-strokes"></a>

## 4.6 A network that rebuilds a stroke as ink

*Learned painter · 22 December 2026 · did not work · counted once*

**We asked:** Can a small network that clears a stroke and refills it make ink that readers see?

**What we did:** A small diffusion network removes a stroke and a 6 px rim from bare papyrus and fills it again, with a switch for ink or bare. It started from the exactly solved linear painter and trained on 243 letters. Three small readers then scored 80 Paris 4 letters.

**What came out:** Its ink over its own bare twin reached 5 % of a moved real letter. Its bare twin alone already reached 79 % over untouched bare papyrus, so the filed word was 'no word' and the painter is not fit for training.

**Numbers:**

- painted ink minus its bare twin, share of a real letter: **5 %** [4, 6]
- painter's bare papyrus minus untouched papyrus: **79 %** [69, 91]
- own test: real letter ranked above bare spot by the ink switch (guessing .5): **.661** [.618, .711]
- shuffled bare papyrus, share of a real letter: **100 %** [88, 114]

**Told with it:** Unchecked by a second program. These readers also take shuffled bare papyrus for ink, so a high score from them alone proves nothing. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Making every pixel anew spoils the papyrus for a reader even when its strength is right; always score the painter's own bare output.

**Programs:** [learned4/gen4c.py](programs/learned4/gen4c.py) (the refilling painter, started from the linear one); [learned4/see4f.py](programs/learned4/see4f.py) (scores painted letters with readers of real ink); [learned4/diff.py](programs/learned4/diff.py) (unfinished painter trained only on ink minus bare)

---

<a id="moved-0139-strokes-as-lessons"></a>

## 4.7 Real 0139 strokes moved onto 0211 papyrus

*Mixed ink · 22 December 2026 · built, never tested · first look*

**We asked:** Can we make training pairs from whole real strokes of one scroll laid on another's bare papyrus?

**What we did:** Whole clear marks from PHerc 0139's public labels, moved onto the ink, were laid on bare PHerc 0211 papyrus and adjusted to that scan's look. Each has a bare twin made by the same steps on the same spot. No reader was run on the finished folders.

**What came out:** The better folder has 750 pairs from 518 different marks. The ink adds 4.6 grey levels over the twin in layers 4 to 7, on purpose weaker than the 11.7 on 0139. Whether a network learns from it is not known.

**Numbers:**

- pairs, strokes and different marks in the second folder: **750 pairs, 851 strokes, 518 marks**
- grey added over the bare twin, layers 4 to 7: **+4.6** [+2.6, +6.6]
- pairs whose twin came partly from unlabelled area: **97 of 750 (12.9 %)**

**Told with it:** How strong and what kind of ink PHerc 0211 has is a choice here, not a measurement. In 0139's label map 0 can also mean nobody looked, so some twins are uncertain.

**Take away:** Check where a public label map was really annotated before using its zeros as bare papyrus.

**Programs:** [learned4/v11ink.py](programs/learned4/v11ink.py) (lays real 0139 strokes on bare papyrus in the target look); [learned4/food_v11.py](programs/learned4/food_v11.py) (writes the pair folder and checks it); [learned4/cut213.py](programs/learned4/cut213.py) (cuts the source strokes); [learned4/marks_l.py](programs/learned4/marks_l.py) (records which cut belongs to which mark)

---

<a id="what-a-painter-must-make"></a>

## 4.8 What painted ink must have for small readers

*What readers see · 22 December 2026 · worked in part · counted once*

**We asked:** Which properties must a painted stroke have so that readers of real ink take it for ink?

**What we did:** Three small readers of ours scored 120 clear Paris 4 letters rebuilt in many ways: from pieces of other letters' ink of several sizes, from a limited list of small patches, or from papyrus filtered towards ink's strengths. From this we wrote two check programs that compare a painter's strokes with moved real ink without any reader.

**What came out:** 32 px pieces of other letters' ink kept 94 % of a moved letter's score and 64 px pieces 97 %. A fixed list of 30 patches of 8 px gave 5 %, 300 gave 77 %. Papyrus given only ink's strengths and short links gave 9 %.

**Numbers:**

- 32 px pieces of other letters' ink, share of own ink moved: **94 %** [83, 107]
- fixed list of 10, 30, 100, 300 patches of 8 px: **1, 5, 22, 77 %**
- host given ink's strengths and short links: **9 %** [3, 15]

**Told with it:** Three small readers that cut-up bare papyrus also fools; the letters were used ones from one scroll. What a reader learns from such paint was not tested. The check programs are a help, not a judge. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Matching strengths is not matching ink: the paint needs a pattern of its own, without seams or damage. Which part of real ink's pattern matters is still not named.

**Programs:** [inkspec/build.py](programs/inkspec/build.py) (builds the rebuilt-letter arms); [inkspec/score1.py](programs/inkspec/score1.py) (scores the arms with three small readers); [inkspec/paintcheck.py](programs/inkspec/paintcheck.py) (compares a painter's strokes with moved real ink); [inkspec/foodcheck.py](programs/inkspec/foodcheck.py) (checks painted crops and twins without a reader); [inkspec/named.py](programs/inkspec/named.py) (measures extra fine pattern, no reader)

---

<a id="fine-detail-of-real-ink"></a>

## 4.9 Real ink's finest detail differs between scrolls

*What ink does · 22 December 2026 · worked · counted twice*

**We asked:** How much finest-grain detail does real ink add to papyrus, and do painters match it?

**What we did:** For clear labelled letters we measured the detail removed by a 2 px blur, layer by layer, against the nearest bare spot of the same outline. We did this on Paris 4 (166 places) and PHerc 0139 (21 places), and trained a simple judge that picks the real letter out of two crops.

**What came out:** In layers 8 to 12 Paris 4 ink adds about 17 % fine detail; 0139 ink adds none that could be shown (+.002, range -.072 to .076), but brightens by up to 8.4 grey levels. The judge picked real ink over painter version 9 in 65 % of pairs and over bare papyrus in 76 % (50 % is guessing).

**Numbers:**

- fine detail added, Paris 4 against 0139, layers 8-12 (log ratio): **+.156 and +.002** [.131, .184] and [-.072, .076]
- brightest layer, greys over bare papyrus, Paris 4 and PHerc 0139: **+3.5 and +8.4**
- judge picks real ink over version 9: **65 % of pairs** [59, 71]

**Told with it:** The labels may carry a model's liking for grainy spots. The main rows were measured again by a second program; the depth and 0139 sections were not all checked. Only 21 places on 0139. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A look measured on one scroll or scan setting need not hold on another; measure it again for each.

**Later:** A later correction moved 0139's labels by about 9 px; after it the fine detail on 0139 was still not shown (+.006).

**Programs:** [fine/read_clear.py](programs/fine/read_clear.py) (measures properties of clear ink against bare spots); [fine/depth.py](programs/fine/depth.py) (detail and brightness by depth inside the stroke); [fine/targets.py](programs/fine/targets.py) (writes the target table for painters); [fine/judge.py](programs/fine/judge.py) (forced-choice judge for the fine band); [fine/judge_paint.py](programs/fine/judge_paint.py) (runs the judge on a new paint)

---

<a id="ink-in-the-finer-scans"></a>

## 4.10 What ink does to papyrus in finer scans

*What ink does · 24 to 26 December 2026 · worked in part · first look*

**We asked:** Using a 2.4 um scan of the same papyrus, what does ink physically change?

**What we did:** On PHerc 0139 we compared inked and bare papyrus in the public 2.4 um and 9.362 um scans. We also predicted the coarse scan from the fine one with a single fitted filter, and compared labelled ink with bare papyrus layer by layer. No network was used for these measurements.

**What came out:** Ink shows as a thin bright skin on the written face that hides part of the fibre pattern; the fibre likeness of the outer layer drops by about a quarter on that face and not on the other. The 2.4 um scan passed through one filter looks .98 to .99 like the coarse scan.

**Numbers:**

- likeness of predicted and real coarse scan (1 = same): **.979, .988, .987**
- ink less bare on the written face, 5 um below the surface, grey: **+4.2** +-1.0
- share of the fibre pattern hidden in the outer 10 um: **about 25 %**
- smooth windows, inked against bare: **17 % against 7 %**

**Told with it:** Development measurements on one scroll, a few dozen patches. A skeptic narrowed them: the machine is only nearly reproduced, and film depth and mass are ranges, not constants.

**Take away:** On 0139 ink is partly a matter of hidden fibres and a smoother face, patchy, not an even coat of brightness.

**Later:** Later the same lab found that real strokes differ hardly more from one another in fine texture than bare papyrus does, and that what its made ink still lacks is not known.

**Programs:** [inkphysics/kernel.py](programs/inkphysics/kernel.py) (what the coarse scan makes of a point of matter); [inkphysics/t23_cover.py](programs/inkphysics/t23_cover.py) (measures whether ink covers the fibres); [inkphysics/t49_fit.py](programs/inkphysics/t49_fit.py) (fits a film to real ink's measured marks)

---

<a id="calculated-film-as-teacher"></a>

## 4.11 Calculated ink as a teacher for readers

*Teaching test · 24 to 26 December 2026 · worked in part · counted once*

**We asked:** Can ink calculated from physics teach a reader as well as real labelled ink?

**What we did:** A generator adds a thin film of matter into bare papyrus and passes only that change through a model of the scanner. Small readers were taught on such strokes and their bare twins, without real labels, and judged on real ink, against the same readers taught on real ink. Filed tests used PHerc 0139, 0009B and 0841; the pass mark was 90 %.

**What came out:** On PHerc 0139 the film taught two simple readers as much as the same number of real ink cells: 108 % [103, 113] and 96 % [92, 100] of the real-ink lesson. A small network that sees the picture got 62 %. On three other scrolls it fell short: 82 % on PHerc 0009B, 72 % on PHerc 0841, and on Paris 4 it failed twice, with 53 % and 42 %. Added beside a strong public reader for reading, it brought nothing sure.

**Numbers:**

- first 0139 test: net on 42 numbers, linear rule, picture net: **108 %, 96 %, 62 %** [103, 113], [92, 100], [50, 79]
- 0009B and 0841, linear rule: **82 %, 72 %**
- Paris 4, two tries: **53 % and 42 %**
- control: film without the scanner model or without phase contrast: **98 %, 94 %**
- reading 0139: plain strong net, rule of calculated ink, rule of real letters (.50 guessing): **.922, .900, .908**

**Told with it:** The small readers hardly need the physics, and the recipes that passed were not the one measured most closely. On Paris 4 some 19 of 100 of the cells lay in a set we had closed, by mistake.

**Take away:** A lesson that simple readers learn from may mean nothing to a strong network; test the control with the physics removed.

**Programs:** [inkphysics/ink.py](programs/inkphysics/ink.py) (adds calculated film ink to any coarse stack); [inkphysics/fineink.py](programs/inkphysics/fineink.py) (lays ink into a 2.4 um scan, then coarsens it); [inkphysics/kernel.py](programs/inkphysics/kernel.py) (scanner response used by both generators); [inkphysics/final_d1.py](programs/inkphysics/final_d1.py) (the first filed teaching test)

---

<a id="what-the-strong-reader-hears"></a>

## 4.12 How a strong reader answers calculated ink

*What readers see · 24 to 27 December 2026 · worked in part · counted twice*

**We asked:** Does the network that won the First Letters prize take calculated ink for ink, and what in real ink does it read?

**What we did:** We asked that network's final version, on windows of PHerc 0139 it had not learned, about calculated strokes, about real strokes with their outer 25 um swapped for bare papyrus, and about bare papyrus made smooth. Each answer is compared with its answer to real ink.

**What came out:** The best calculated ink drew .44 of the answer to real ink, the same plates without matter .04. The skin of real ink, moved onto other papyrus, kept .41 on the 13 strokes we ship elsewhere and .51 on all 18. A wholly even skin without any ink drew .80 and .84. And 45 of 397 small blank pieces held a spot the network called ink.

**Numbers:**

- calculated plate ink, share of answer to real ink: **.44** [.28, .61]
- real skin laid on strange bare papyrus: **.51** [.31, .78]
- wholly even skin without ink: **.84**
- blank pieces with a false ink spot: **45 of 397**

**Told with it:** The filed word for the calculated ink was 'in part, ink or only its shape is not known'. One scroll. The .51 is no ceiling for calculated ink.

**Take away:** A strong reader answers to smooth, torn or cracked papyrus too, so its voice alone is not evidence of ink.

**Later:** A newer version of the plate ink that needs only the coarse scan was built on 27 December and never shown to a network.

**Programs:** [inkphysics/winner.py](programs/inkphysics/winner.py) (asks the prize-winning network about calculated strokes); [inkphysics/transplant.py](programs/inkphysics/transplant.py) (moves parts of real ink onto bare papyrus); [inkphysics/plates/plates.py](programs/inkphysics/plates/plates.py) (lays plate-shaped ink from the coarse scan alone)

---

<a id="what-small-and-strong-readers-see"></a>

## 4.13 What readers see in real ink, and false ink

*What readers see · 22 December 2026 · worked in part · counted twice*

**We asked:** Which part of real ink do readers respond to, and can they be fooled without ink?

**What we did:** On 120 clear Paris 4 letters we pasted parts of real ink, changed layer order and position, and changed bare papyrus one way at a time. Every arm had a bare twin. Three small readers of ours and a strong public ink reader (argus3) scored them.

**What came out:** Another letter's ink scored 100 % of a moved real letter with the small readers and 94 % with argus3; painter version 9 scored 1 % and 11 %. Bare papyrus shuffled in 8 px blocks scored 90 %, a drawn net of thin dark lines 95 %. Reversing the layers left 7 %.

**Numbers:**

- another letter's ink, small readers and argus3: **100 %, 94 %**
- bare papyrus shuffled in 8 px blocks: **90 %** [73, 109]
- drawn dark lines 20, 10, 5 grey deep: **95, 53, 4 %**
- all layers reversed: **7 %** [-3, 16]

**Told with it:** One scroll, one side; the letters also chose the questions, and a model picked them. What makes real ink ink was not named. Nothing here says what a reader learns. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A low score safely means a small reader does not see a paint; a high score does not prove ink. Always include damaged bare papyrus.

**Programs:** [seen/probe.py](programs/seen/probe.py) (changes one ingredient at a time on bare papyrus); [seen/order.py](programs/seen/order.py) (changes the order and position of layers); [seen/cracks.py](programs/seen/cracks.py) (draws cracks, plates and steps on bare papyrus); [seen/argus2c.py](programs/seen/argus2c.py) (the same questions for argus3 on the processor); [seen/read.py](programs/seen/read.py) (reads the rounds by their filed rules)

---

<a id="labels-beside-ink-on-0139"></a>

## 4.14 Public ink labels lie beside the ink

*Measuring tool · 22 December 2026 · worked · counted twice*

**We asked:** Do the public ink labels lie on the ink in the coarse scans, and how does 0139's ink look once they do?

**What we did:** We compared the public meshes, pictures of the fine and coarse scans, and the ink itself. Labels drawn on a finer scan sit down and right of the ink on the coarse scan. We derived a shift rule and then measured 0139's ink again with the labels moved.

**What came out:** On 0139 the labels lay 8.69 px down and 8.83 px right. The rule is 10 x (1 - f / c) px, for label pixel size f and scan pixel size c. With labels moved, clear-letter brightness in layers 4 to 7 was +8.8 grey against +8.1 before, and layer 8 rose by 2.3.

**Numbers:**

- label offset on 0139, px: **8.69 down, 8.83 right**
- predicted offset from the cause: **8.79 px**
- clear letters, brightness layers 4-7, before and after: **+8.1 and +8.8 grey** [5.1, 11.2] and [5.7, 12.0]

**Told with it:** For PHerc 0814, 0500P2 and 0343P no pictures were compared; the shift rests on meshes and the rule. Offsets vary by 1 to 2 px within a piece. Moving a label corrects its place, not its truth. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Check label alignment before cutting or moving real ink: with a 9 px shift about a fifth of a cut lay beside the ink, and about half for thin strokes.

**Programs:** [ink139/offset.py](programs/ink139/offset.py) (writes the measured offset of the labels); [ink139/allpieces.py](programs/ink139/allpieces.py) (predicts offsets per piece from public meshes); [ink139/strokes.py](programs/ink139/strokes.py) (ink profile against distance to the moved label edge); [ink139/mk139d.py](programs/ink139/mk139d.py) (rebuilds the painter's tables with moved labels)

---

<a id="loosened-surface-under-ink"></a>

## 4.15 Does ink loosen the surface from its fibres?

*What ink does · 24 December 2026 · worked in part · counted once*

**We asked:** Under real ink the surface follows the fibres beneath less closely; is that ink, and does the strong reader read it?

**What we did:** We attacked another lab's finding on PHerc 0139 with our own programs: a second measure immune to brightness, bare controls, strokes loosened artificially, and a seam made from bare papyrus alone.

**What came out:** The looser surface came back (.74 of bare papyrus, where 1 is no change). As a cause of the winner network's answer it broke: a bare sheet with a seam, without ink, drew +1.80 against real ink's +1.86. A single stroke was looser than bare in only 62 of 100 pairs (50 is guessing).

**Numbers:**

- fibre-following under ink, relative to bare (first measure): **.74** [.68, .80]
- network answer to a seam without ink, and to real ink (log odds): **+1.80 and +1.86**
- single strokes looser than bare: **62 of 100 pairs**

**Told with it:** PHerc 0139 only. How much of the looseness is the ink's and how much the choice of the models that helped draw the labels is open.

**Take away:** A network's answer must not judge made ink: a louder answer is not a better stroke. Use a bare seam as the zero in teaching tests.

**Later:** The first lab withdrew its own claim that the looseness makes up a third to a half of the network's answer.

**Programs:** [breakink/bystroke.py](programs/breakink/bystroke.py) (repeats the measure with errors by whole strokes); [breakink/rimwin2.py](programs/breakink/rimwin2.py) (differences with errors by whole windows); [breakink/doors.py](programs/breakink/doors.py) (how often perfect made ink would fail by chance)

---

<a id="damaged-papyrus-taken-for-ink"></a>

## 4.16 Damaged bare papyrus passes for ink

*What readers see · 22 December 2026 · built, never tested · counted once*

**We asked:** Does a strong public ink reader take damaged bare papyrus for ink, and can we teach that it is not?

**What we did:** We damaged bare papyrus inside letter-shaped areas and scored it with argus3. We then made 4,200 training crops: damaged bare papyrus labelled bare, paired with real letters damaged the same way and labelled ink.

**What came out:** argus3 scored shuffled 8 px squares at 107 % and brightness steps at 102 % of a real letter. The crops passed checks by separate code; no result shows that they help a reader, because the training test was cancelled.

**Numbers:**

- argus3 on shuffled squares and brightness steps, share of a real letter: **107 %, 102 %**
- training crops made: **4,200**

**Told with it:** Letter-shaped damage with hard edges, on one scroll the reader had learned from; no rate for real damage. Whether the crops help training is not shown.

**Take away:** Teach damaged papyrus in both forms, with and without ink, so that damage never tells the answer.

**Programs:** [notink/spoil.py](programs/notink/spoil.py) (makes damaged bare and letter crops in pairs); [notink/check9.py](programs/notink/check9.py) (checks the stored crops with separate code); [notink/fooled.py](programs/notink/fooled.py) (asks readers about other kinds of damage)

---

<a id="what-a-network-hears-in-real-ink"></a>

## 4.17 What a strong reader hears in real ink

*What readers see · 24 December 2026 · worked in part · counted twice*

**We asked:** What does the reader that won the First Letters prize see in real ink of PHerc 0139 that no made ink has?

**What we did:** On PHerc 0139 windings the reader had not learned, parts of real ink were put onto bare papyrus, or taken out of real strokes: averages, fine and slow greys, depth layers, surface height, and whole columns of voxels moved once along the smoothed sheet surface. The reader's answer was compared with its answer to real ink minus bare papyrus. Without the reader, we also measured how closely the fine surface height follows the fibres just beneath, on 0139 and on PHerc 0009B.

**What came out:** Moving real ink's whole columns onto bare papyrus gave .77 [.55, .99] of real ink's answer (1 = all of it, 0 = none); giving bare papyrus ink's measured averages gave about .07 to .10. Levelling the fine height of bare papyrus, with no ink at all, made the reader answer more than real ink did (+2.92 against +1.42 log odds on the first set of places). Under real ink on 0139 the surface followed its fibres only .68 [.56, .80] as closely as under the same outlines on bare papyrus.

**Numbers:**

- share of real ink's answer from its whole columns moved to bare papyrus: **.77** 99 % [.55, .99]; a bare piece moved the same way -.09 [-.23, .00]
- share from mean grey, height, looseness and depth links given as numbers: **.07 to .10**
- levelled bare papyrus, change in log odds (two sets of places): **+2.92 / +3.14** real ink: +1.42 / +1.63
- how closely the surface follows its fibres under real ink on 0139: **.68** [.56, .80]
- the same measure on PHerc 0009B, 49 strokes (not on the same scale as 0139): **.19** [-.04, .41]

**Told with it:** One reader and mainly one scroll; donor and ground were the same scroll; several ranges are wide and some figures were not recounted. This shows what the reader answers to, not what teaches a reader. The labels of 0139 were partly made with networks, and the 0009B result is thin.

**Take away:** Made ink with the right averages was not ink for this reader: it needed the whole fine pattern through all depths. Such a reader can also answer to a surface change with no ink, so test made ink beside bare papyrus treated the same way.

**Later:** A later page found that the surface measure had counted guessed surface points; the mended measure read .68 [.63, .74] on the same 453 strokes of 0139, and a planned test of how large a moved patch must be has no result.

**Programs:** [mark/twins.py](programs/mark/twins.py) (puts parts of real ink on bare papyrus and asks the reader); [mark/form3.py](programs/mark/form3.py) (tests which form of the fine greys the reader reads); [mark/relief.py](programs/mark/relief.py) (separates surface height, depth greys and place); [mark/dose5.py](programs/mark/dose5.py) (misfits or levels bare papyrus, with no ink); [mark/level.py](programs/mark/level.py) (measures how far surface height follows the fibres); [mark/second.py](programs/mark/second.py) (the same surface measure on PHerc 0009B); [mark/patch2.py](programs/mark/patch2.py) (asks how large a moved patch must be)
