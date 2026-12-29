# 4. Learned painters, the physics of ink, what readers see

21 to 27 December 2026. Painters that learn from real strokes, a calculated film seen through a model of the scanner, measurements on the finer scans, and what readers take for ink.

| | Test | Kind | Outcome |
|---|---|---|---|
| 4.1 | [Paint matching real ink's averages is not seen](#paint-matched-to-real-averages) | calculated ink | did not work |
| 4.2 | [First learned painter: its ink is not seen](#first-learned-painter) | learned painter | did not work |
| 4.3 | [A missing control; faint marks ignore the lines](#fine-pattern-clue-and-faint-marks) | measuring tool | test was faulty |
| 4.4 | [Changing overall contrast in training does nothing](#contrast-change-does-nothing) | measuring tool | worked |
| 4.5 | [Real ink cut into blocks, laid on new shapes](#real-ink-blocks-on-new-shapes) | mixed ink | worked in part |
| 4.6 | [A stream of new painted strokes, not proven seen](#stream-of-new-painted-ink) | calculated ink | built, never tested |
| 4.7 | [A network that rebuilds a stroke as ink](#painter-that-refills-strokes) | learned painter | did not work |
| 4.8 | [Real 0139 strokes moved onto 0211 papyrus](#moved-0139-strokes-as-lessons) | mixed ink | built, never tested |
| 4.9 | [What painted ink must have for small readers](#what-a-painter-must-make) | what readers see | worked in part |
| 4.10 | [Real ink's finest detail differs between scrolls](#fine-detail-of-real-ink) | what ink does | worked |
| 4.11 | [What readers see in real ink, and false ink](#what-small-and-strong-readers-see) | what readers see | worked in part |
| 4.12 | [Public ink labels lie beside the ink](#labels-beside-ink-on-0139) | measuring tool | worked |
| 4.13 | [Damaged bare papyrus passes for ink](#damaged-papyrus-taken-for-ink) | what readers see | built, never tested |
| 4.14 | [Made-up world: does a reader keep climbing with letters?](#made-up-world-how-far-more-letters-go) | teaching test | worked |
| 4.15 | [Made-up world: stretching a small stock of letters](#made-up-world-stretching-few-letters) | mixed ink | did not work |
| 4.16 | [Made-up world: ink that differs from letter to letter](#made-up-world-varied-ink-and-easy-trait) | teaching test | worked in part |
| 4.17 | [Anything sharper than the scan stands out](#sharper-than-the-scan-stands-out) | what readers see | did not work |
| 4.18 | [No cracks found in clear real ink](#no-cracks-seen-in-clear-ink) | what ink does | not shown |
| 4.19 | [45 local measures explain little of readers](#45-local-numbers-explain-little) | what readers see | did not work |
| 4.20 | [How many letters does a learned painter need?](#how-many-letters-for-a-painter) | learned painter | worked in part |
| 4.21 | [A check for paint that needs no reader](#checking-paint-without-a-reader) | measuring tool | worked in part |
| 4.22 | [Faint ink is about 7 percent brighter](#faint-ink-with-straight-labels) | what ink does | worked in part |
| 4.23 | [Re-cutting the ink bank on straight labels](#ink-label-bank-and-painter-flaw) | mixed ink | worked in part |
| 4.24 | [What we knew of ink, tested with straight labels](#what-stands-with-straight-labels) | what ink does | worked |
| 4.25 | [What ink does to papyrus in finer scans](#ink-in-the-finer-scans) | what ink does | worked in part |
| 4.26 | [Calculated ink as a teacher for readers](#calculated-film-as-teacher) | teaching test | worked in part |
| 4.27 | [How a strong reader answers calculated ink](#what-the-strong-reader-hears) | what readers see | worked in part |
| 4.28 | [Does ink loosen the surface from its fibres?](#loosened-surface-under-ink) | what ink does | worked in part |
| 4.29 | [What a strong reader hears in real ink](#what-a-network-hears-in-real-ink) | what readers see | worked in part |
| 4.30 | [Is the coarse scan a filtered fine scan?](#coarse-scan-as-filtered-fine-scan) | what ink does | worked in part |
| 4.31 | [Where does ink lie: skin, thickness or weight?](#ink-depth-thickness-mass) | what ink does | worked in part |
| 4.32 | [Does a calculated film give real ink its look?](#calculated-film-look) | calculated ink | worked |
| 4.33 | [Finding a film that teaches, by trying forms](#first-calculated-film-teaching) | teaching test | worked |
| 4.34 | [A small picture net does not learn calculated ink](#small-picture-net-fails) | teaching test | did not work |
| 4.35 | [The place alone teaches almost like real ink](#place-alone-teaches) | measuring tool | worked |
| 4.36 | [How little ink could this scan show at best](#how-thin-ink-could-be-read) | measuring tool | not shown |
| 4.37 | [Ink comes in spots of uneven strength](#ink-spot-size-and-strength) | what ink does | worked |
| 4.38 | [A film fitted to the fine scan](#film-measured-in-fine-scan) | calculated ink | worked in part |
| 4.39 | [A smooth skin makes the strong reader say ink](#smooth-skin-wins-strong-reader) | what readers see | worked in part |
| 4.40 | [Which waves and depths the strong reader uses](#which-part-of-real-ink-the-net-reads) | what readers see | worked in part |
| 4.41 | [Does ink press loose fibres into the papyrus?](#loose-fibres-pressed-down) | what ink does | worked in part |
| 4.42 | [A face finder ran into the neighbouring sheet](#face-finding-fault) | measuring tool | worked |
| 4.43 | [On a scroll it knows, nothing can be shown](#best-reader-judge-blind) | measuring tool | test was faulty |
| 4.44 | [The reader answers most where the skin is faint](#reader-answer-not-following-skin) | what readers see | not shown |
| 4.45 | [Should calculated ink fill the hollows?](#ink-in-the-hollows) | calculated ink | did not work |
| 4.46 | [Is the split between layers from soot or pressure?](#soot-or-cut) | what ink does | not shown |
| 4.47 | [Real ink hides about four fibre lines in ten](#fibre-lines-hidden-under-ink) | what ink does | worked |
| 4.48 | [Right statistics alone do not make ink](#two-point-statistics-do-not-make-ink) | what readers see | did not work |
| 4.49 | [Bare papyrus the strong reader takes for ink](#false-friends-bare-papyrus) | what readers see | worked in part |
| 4.50 | [Three false ink spots seen in the fine scan](#friends-in-the-fine-scan) | what readers see | not shown |
| 4.51 | [The strong reader reads the top 25 um](#net-wants-top-texture) | what readers see | worked |
| 4.52 | [Does calculated ink fail because papyrus shows through?](#own-papyrus-hidden-claim-withdrawn) | what readers see | did not work |
| 4.53 | [Which physical form of ink does the reader hear?](#twenty-nine-forms-of-ink) | calculated ink | worked in part |
| 4.54 | [Does the reader hear ink's relief or density?](#relief-or-density) | what readers see | worked |
| 4.55 | [Smoothed bare papyrus passes for ink](#smoothness-is-ink-to-the-reader) | what readers see | worked |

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

<a id="first-learned-painter"></a>

## 4.2 First learned painter: its ink is not seen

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

## 4.3 A missing control; faint marks ignore the lines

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

<a id="contrast-change-does-nothing"></a>

## 4.4 Changing overall contrast in training does nothing

*Measuring tool · 21 December 2026 · worked · counted once*

**We asked:** Does a planned random contrast change of training crops, painted or real, reach the reader at all?

**What we did:** A second program ran the real frozen reader on made-up crops with gain changes, depth curves, shifts and stretches.

**What came out:** A gain of 1.28 or 1.65 changed the reader's first stage by 0.000000, because it rescales every crop. A shift by 2 layers changed it by 13 %, a stretch of 10 % by 20 %.

**Numbers:**

- effect of a gain change on the first stage: **0.000000**
- effect of shift and stretch: **13 % and 20 %**

**Told with it:** Read on one frozen reader with made-up crops.

**Take away:** Check that a change of the training images survives the network's own normalisation before testing whether it helps.

**Programs:** [keeplearn/levers.py](programs/keeplearn/levers.py) (the planned changes of training crops)

---

<a id="real-ink-blocks-on-new-shapes"></a>

## 4.5 Real ink cut into blocks, laid on new shapes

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

<a id="stream-of-new-painted-ink"></a>

## 4.6 A stream of new painted strokes, not proven seen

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

## 4.7 A network that rebuilds a stroke as ink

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

## 4.8 Real 0139 strokes moved onto 0211 papyrus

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

## 4.9 What painted ink must have for small readers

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

## 4.10 Real ink's finest detail differs between scrolls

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

<a id="what-small-and-strong-readers-see"></a>

## 4.11 What readers see in real ink, and false ink

*What readers see · 22 December 2026 · worked in part · counted twice*

**We asked:** Which part of real ink do readers respond to, and can they be fooled without ink?

**What we did:** On 120 clear Paris 4 letters we pasted parts of real ink, changed layer order and position, and changed bare papyrus one way at a time. Every arm had a bare twin. Three small readers of ours and a strong public ink reader (argus3) scored them.

**What came out:** Another letter's ink scored 100 % of a moved real letter with the small readers and 94 % with Argus V3; painter version 9 scored 1 % and 11 %. Three times as strong it drew 37 % [31, 44] from Argus V3, ten times as strong 68 % [60, 78]; the small readers saw no more of it at any strength. Bare papyrus shuffled in 8 px blocks scored 90 %, a drawn net of thin dark lines 95 %. Reversing the layers left 7 %.

**Numbers:**

- another letter's ink, small readers and argus3: **100 %, 94 %**
- bare papyrus shuffled in 8 px blocks: **90 %** [73, 109]
- drawn dark lines 20, 10, 5 grey deep: **95, 53, 4 %**
- all layers reversed: **7 %** [-3, 16]
- painter 9 three times as strong, small readers and Argus V3: **-1 % and 37 %** [31, 44] for the second
- painter 9 ten times as strong: **-21 % and 68 %** [60, 78] for the second
- a real letter in its place, small readers (rank points): **+.428** [.384, .476]
- the same letter on other bare papyrus, less a bare twin: **+.467** [.420, .515]

**Told with it:** One scroll, one side; the letters also chose the questions, and a model picked them. What makes real ink ink was not named. Nothing here says what a reader learns. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A low score safely means a small reader does not see a paint; a high score does not prove ink. Always include damaged bare papyrus.

**Programs:** [seen/probe.py](programs/seen/probe.py) (changes one ingredient at a time on bare papyrus); [seen/order.py](programs/seen/order.py) (changes the order and position of layers); [seen/cracks.py](programs/seen/cracks.py) (draws cracks, plates and steps on bare papyrus); [seen/argus2c.py](programs/seen/argus2c.py) (the same questions for argus3 on the processor); [seen/read.py](programs/seen/read.py) (reads the rounds by their filed rules)

---

<a id="labels-beside-ink-on-0139"></a>

## 4.12 Public ink labels lie beside the ink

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

<a id="damaged-papyrus-taken-for-ink"></a>

## 4.13 Damaged bare papyrus passes for ink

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

<a id="made-up-world-how-far-more-letters-go"></a>

## 4.14 Made-up world: does a reader keep climbing with letters?

*Teaching test · 22 December 2026 · worked · first look*

**We asked:** With always-new made letters, how far does a small reader climb, and is there a ceiling below perfect?

**What we did:** We built a world of made-up papyrus with two-bar 'letters', where the best possible score can be computed exactly. Small networks were trained on up to 1024 times the first amount of 320 crops.

**What came out:** Guessing is .500 and the best possible at least .905. The best network went from .735 at 1x to .880 at 1024x, still climbing. With ink that is only faintly brighter and blurred, no reader can pass .68.

**Numbers:**

- best network from 1x to 1024x (three starts): **.735 to .880**
- best possible score in the main world: **.9048** +- .0037
- best possible with faint blurred ink and no fine detail: **.6808** +- .0051

**Told with it:** Nothing here is about real ink or papyrus. The network was told how the papyrus is built. 1024x is the area of only about 5,120 ordinary crops.

**Take away:** A flat learning curve can be the limit of the ink you make, not of the reader.

**Programs:** [scale_net/fw.py](programs/scale_net/fw.py) (the made-up world); [scale_net/ceil_f.py](programs/scale_net/ceil_f.py) (computes the best possible score)

---

<a id="made-up-world-stretching-few-letters"></a>

## 4.15 Made-up world: stretching a small stock of letters

*Mixed ink · 22 December 2026 · did not work · first look*

**We asked:** When there are only a few real letters, does cutting, mixing or repainting them beat showing them again and again?

**What we did:** In the made-up world a stock of 1,280 letters was repeated, cut into blocks, cut out loosely or tightly, or replaced by paint with the right average look.

**What came out:** Plain repeating reached .817 and .821 at its best; and all-new letters did better still. No method that could also be done with real letters beat repeating. Cutting tightly along the outline gave .643, paint with only the right average look .658.

**Numbers:**

- stock repeated as it is, best moment: **.817 and .821**
- letters cut out tightly along their outline: **.643 and .641**
- only paint with the right average look: **.658**
- large 8 px blocks of stock ink in new outlines: **.811 and .810**

**Told with it:** Made-up world, one or two starts, no filed word. 13 % of ink pixels were wrongly labelled bare in the loose cut. Small blocks suffer from blending at this tiny scale.

**Take away:** A tight cut can teach the cut's edge instead of the ink; check this before building letters from pieces.

**Programs:** [scale_net/fw.py](programs/scale_net/fw.py) (the made-up world); [scale_net/read_cut.py](programs/scale_net/read_cut.py) (reads the cut arms)

---

<a id="made-up-world-varied-ink-and-easy-trait"></a>

## 4.16 Made-up world: ink that differs from letter to letter

*Teaching test · 22 December 2026 · worked in part · first look*

**We asked:** Does a reader taught many kinds of ink, or given a fine-pattern input, cope better with ink unlike its lessons?

**What we did:** In a made-up world, readers of two sizes were trained with one kind or with varied kinds of ink, with and without an extra input showing the fine pattern, and with that input hidden half the time. Three starts.

**What came out:** Ink that differs from letter to letter gained +.090 on ink that shows only by brightness but cost about .028 at home. The fine-pattern input gained +.119 on patterned ink and lost .073 on brightness-only ink. Hiding it half the time did not cure this (-.004 [-.010, +.002]).

**Numbers:**

- ink that differs: cost at home, gain on brightness-only ink: **.028 and +.090**
- fine-pattern input: patterned ink, brightness-only ink: **+.119 and -.073**
- hiding the input half the time: **-.004** [-.010, +.002]

**Told with it:** Made-up world only; the varied-ink cost could be luck after nine tries. The test with hiding was not checked by a second program.

**Take away:** A reader leans on the easiest trait of the ink it is taught and neglects the others.

**Programs:** [scale_big/train3.py](programs/scale_big/train3.py) (trains the made-up-world arms); [scale_big/read_v3.py](programs/scale_big/read_v3.py) (reads them); [scale_big/read_hide.py](programs/scale_big/read_hide.py) (reads the hiding test)

---

<a id="sharper-than-the-scan-stands-out"></a>

## 4.17 Anything sharper than the scan stands out

*What readers see · 22 December 2026 · did not work · first look*

**We asked:** On real bare papyrus, how much more visible is a laid stroke to a grain-aware reader if it is sharper than the scan?

**What we did:** Drawn strokes were added to 143 bare spots of PHerc 0139 and measured with a simple reader, after a step that removes the grain shared between layers, as planned for a large network.

**What came out:** A sharp drawn stroke stood out 2.26 [2.14, 2.35] times as much after the step; with a stroke as soft as a scan shows it the factor was about 1.01, so no support for the step.

**Numbers:**

- sharp stroke, visibility with the step: **2.26** [2.14, 2.35]
- soft stroke, visibility with the step: **1.01** [1.00, 1.02]

**Told with it:** Simple reader, drawn strokes, one scroll; the soft stroke's 2 px blur is a guess. Not fully checked.

**Take away:** Blur made strokes to the scan's own sharpness before believing any gain measured on them.

**Programs:** [scale_big/door_real.py](programs/scale_big/door_real.py) (sharp strokes on real bare papyrus); [scale_big/door_soft.py](programs/scale_big/door_soft.py) (the same with soft strokes)

---

<a id="no-cracks-seen-in-clear-ink"></a>

## 4.18 No cracks found in clear real ink

*What ink does · 22 December 2026 · not shown · first look*

**We asked:** Does clear real ink show a net of fine cracks that a painter should draw?

**What we did:** On 120 clear Paris 4 letters we counted thin lines and sharp steps against bare spots, and planted made-up crack nets of 5 and 10 grey levels and small steps to see what the counts would show. No reader was used.

**What came out:** Real letters had no more thin dark lines than bare papyrus (-.08 [-.33, +.16] in units of the bare spread); a crack net 10 grey deep would read -.66. Sharp steps were fewer (-.39 [-.60, -.17]), which planted steps also cause.

**Numbers:**

- thin dark lines, real letters: **-.08** [-.33, +.16]
- sharp steps, real letters: **-.39** [-.60, -.17]

**Told with it:** Cracks 10 grey deep are excluded, 5 grey only unlikely, small steps not excluded. One scroll; letters picked by a model. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Do not paint cracks into Paris 4 ink; a drawn net of thin dark lines also fools small readers without any ink.

**Programs:** [seen/edges.py](programs/seen/edges.py) (counts lines and steps); [seen/cracks.py](programs/seen/cracks.py) (plants made-up cracks)

---

<a id="45-local-numbers-explain-little"></a>

## 4.19 45 local measures explain little of readers

*What readers see · 22 December 2026 · did not work · first look*

**We asked:** Can plain local numbers of the scan predict, spot by spot, what a real-ink reader answers?

**What we did:** At 111,981 spots of 120 letters and bare spots we measured 45 numbers (brightness, strength by size, links between layers, line direction). A curved model learned the readers' answer from them and was scored on places it had not seen.

**What came out:** The 45 numbers explained 4 % of the readers' answer. They ranked 77 % of letters above their bare spot, the readers 98 % (50 % is guessing).

**Numbers:**

- share of the readers' answer explained: **0.04**
- letters above their bare spot: readers, the numbers: **98 % and 77 %**

**Told with it:** Three small readers, used letters of one scroll; other models of the same numbers did somewhat worse or better (62 to 73 % on a re-check). Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Matching a list of local statistics is not enough to make ink that these readers see.

**Programs:** [seen/probe.py](programs/seen/probe.py) (measures the numbers and fits the model)

---

<a id="how-many-letters-for-a-painter"></a>

## 4.20 How many letters does a learned painter need?

*Learned painter · 22 December 2026 · worked in part · first look*

**We asked:** How much of the common ink mark can a painter learn from a given number of real letters, and does a network add to a solved linear painter?

**What we did:** A linear painter was solved exactly from real letters of PHerc 0139 and Paris 4, with whole pieces held out. A small network starting from scratch, and one starting from the linear painter, were compared on letters at places never seen.

**What came out:** 160 clear letters gave about half of what could be gained; four fifths needs very roughly 500 (100 to 800), from new places. From scratch the network hardly learned its ink switch (+.01 % of the loss); the linear painter got +.31 % [+.18, +.44].

**Numbers:**

- what 160 letters give: **about half of the possible gain**
- letters needed for four fifths: **about 500** 100 to 800
- best linear painter on unseen places: **+.31 % of the loss** [+.18, +.44]
- difference between letters against the common mark: **about eighty times**

**Told with it:** Unchecked except by one skeptic. Gains are in a training loss, not in a reader's score. An earlier answer of 2,000 letters was wrong as worded. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Solve the linear painter first; a painter that learns only the common mark learns a small part of a stroke.

**Later:** The trained painter learned mostly papyrus and a little about ink, and was judged not fit for training.

**Programs:** [learned4/lin.py](programs/learned4/lin.py) (solves the linear painter); [learned4/gen4c.py](programs/learned4/gen4c.py) (network starting from the linear painter); [learned4/ceiling.py](programs/learned4/ceiling.py) (estimates the possible gain)

---

<a id="checking-paint-without-a-reader"></a>

## 4.21 A check for paint that needs no reader

*Measuring tool · 22 December 2026 · worked in part · counted once*

**We asked:** Can a program tell bad paint from moved real ink without running any reader?

**What we did:** From measured properties of moved real ink (its own pattern, links between layers, grain, no seams, no dark lines) we wrote two checking programs and tried them on eleven fakes, version 9 paint, and real and bare sets.

**What came out:** 11 of 11 fakes failed and 7 of 7 real or bare sets passed, on both halves. It does not catch bad paint in general: a photographic negative of the host passed every line.

**Numbers:**

- fakes failed and good sets passed: **11 of 11 and 7 of 7**
- a fake that passes: **the host turned negative**

**Told with it:** The lines, the bar and the fakes were chosen together after both halves had been seen. A pass does not mean the paint is ink; at least 40 strokes are needed. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Use such a check to say what is wrong with a paint; its silence proves nothing.

**Programs:** [inkspec/paintcheck.py](programs/inkspec/paintcheck.py) (checks paint against real Paris 4 ink); [inkspec/foodcheck.py](programs/inkspec/foodcheck.py) (checks a batch of made crops); [inkspec/foodfolder.py](programs/inkspec/foodfolder.py) (checks a folder of made crops)

---

<a id="faint-ink-with-straight-labels"></a>

## 4.22 Faint ink is about 7 percent brighter

*What ink does · 22 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know how much brighter faint ink is than bare papyrus once the crooked labels are moved onto the ink.

**What we did:** 449 faint letters (437 of PHerc 0139) were measured with labels as they lie, moved by each window's own shift, and moved the wrong way, each with an ink-free twin.

**What came out:** Faint ink is about 7 % (3 to 11) brighter in each of four layers at the surface and stands out weakly: 61 % of letters are brighter than their bare spots, 48 % of the twins. That straight labels raise the number is likely but not shown (factor 1.17 [.90, 1.59]).

**Numbers:**

- brightening in each of four layers: **about 7 %** 3 to 11
- factor for straight labels: **1.17** [.90, 1.59]
- letters and twins brighter than their bare spots: **61 % and 48 %**

**Told with it:** Says next to nothing about PHerc 0814; a second program recounted the first version.

**Take away:** Paint faint ink at about this strength, and show the range.

**Programs:** [ink139/f449.py](programs/ink139/f449.py) (reads the 449 faint letters); [ink139/f449b.py](programs/ink139/f449b.py) (second reading with one set of bare spots)

---

<a id="ink-label-bank-and-painter-flaw"></a>

## 4.23 Re-cutting the ink bank on straight labels

*Mixed ink · 22 December 2026 · worked in part · counted twice*

**We asked:** After moving 0139's labels onto the ink we wanted to know whether the painter's tables and ink blocks get better.

**What we did:** Depth tables and a bank of real ink blocks were cut again with straight labels and painted on 60 bare places a side.

**What came out:** Layers 8 and 9 got 44 % and 63 % stronger; the blocks were 1.2 grey stronger when cut on the ink. As laid by the painter no gain over the bare twin was shown. A flaw was found: spots deep in a stroke always got one of the same 20 blocks.

**Numbers:**

- old bank: share of px under a stroke that lie on ink: **82 %** [80, 84]
- same block positions cut on the ink, grey: **+1.2** [.4, 2.1]
- painted block gain over bare twin, grey: **-1.3** [-2.8, .2]

**Told with it:** No reader was trained with the new bank.

**Take away:** Check a painter for places where it can only pick few donors.

**Programs:** [ink139/mk139d.py](programs/ink139/mk139d.py) (cuts the depth tables again); [ink139/mkbank139d.py](programs/ink139/mkbank139d.py) (cuts the block bank); [ink139/inkquilt_ties.py](programs/ink139/inkquilt_ties.py) (the proposed repair of the painter)

---

<a id="what-stands-with-straight-labels"></a>

## 4.24 What we knew of ink, tested with straight labels

*What ink does · 22 December 2026 · worked · counted twice*

**We asked:** The labels of PHerc 0139 lay beside the ink. Which of our earlier statements about its ink still stand once they are moved?

**What we did:** We went through 61 of our earlier statements about the ink of PHerc 0139 and measured the doubtful ones again with the labels moved onto the ink, with ink-free twins beside them.

**What came out:** These stand: the ink is brighter, most of all at layer 6, has none of the fine grain that Paris 4's ink has, and is weak letter by letter. The soft edge of our paint falls: a sharp edge seen through crooked labels looks just as soft. Faint ink measured again is +.281 [.156, .398] brighter over four layers together, +.289 [.060, .503] against its twin.

**Numbers:**

- statements looked at: **61**
- faint ink measured again, four layers together: **+.281** [.156, .398]
- the same less its twin: **+.289** [.060, .503]

**Told with it:** One scroll. The right strength for paint stays open within a factor of nearly two. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** When a label turns out to be crooked, go through everything that was measured with it.

---

<a id="ink-in-the-finer-scans"></a>

## 4.25 What ink does to papyrus in finer scans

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

## 4.26 Calculated ink as a teacher for readers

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

## 4.27 How a strong reader answers calculated ink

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

<a id="loosened-surface-under-ink"></a>

## 4.28 Does ink loosen the surface from its fibres?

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

<a id="what-a-network-hears-in-real-ink"></a>

## 4.29 What a strong reader hears in real ink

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

---

<a id="coarse-scan-as-filtered-fine-scan"></a>

## 4.30 Is the coarse scan a filtered fine scan?

*What ink does · 24 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether a scan of the same papyrus at 9.4 um can be predicted from a finer one, so that ink calculated in the fine scan can be carried into the coarse one.

**What we did:** One linear filter was fitted between the 2.4 um (and 1.13 um) scan and the 9.4 um scan of PHerc 0139 and judged on patches it was not fitted on. The left-over was compared with the noise, and three scans were compared with each other.

**What came out:** Predicted and real coarse scan agreed .979 to .988 (1 = same). From waves of 3 px up what is left over is near the noise; under 3 px it is not. Our own bar (left over under 1.25 times the noise seen in air) failed in every band, and far from the turning axis the coarse scan was blurrier than predicted.

**Numbers:**

- likeness of predicted and real coarse scan on three held-out patches: **.979, .988, .987**
- contrast of the real over the predicted scan far from the axis: **.61 to .94**
- the filed bar: **failed in every band**

**Told with it:** Few patches of one scroll. A second reader of our work narrowed the claim; the cause of the blurred outer zone is not proven.

**Take away:** A finer scan can stand in for the machine down to about 3 px, but check the outer part of a roll before using it.

**Programs:** [inkphysics/mach.py](programs/inkphysics/mach.py) (fits the filter between two scans); [inkphysics/t13_bands.py](programs/inkphysics/t13_bands.py) (share explained, band by band); [inkphysics/t14_triple.py](programs/inkphysics/t14_triple.py) (compares three scans of the same papyrus)

---

<a id="ink-depth-thickness-mass"></a>

## 4.31 Where does ink lie: skin, thickness or weight?

*What ink does · 24 December 2026 to 26 December 2026 · worked in part · withdrawn*

**We asked:** We wanted to know how deep ink reaches, how much it weighs and whether it thickens the sheet.

**What we did:** We lined up columns of PHerc 0139 on their own surface in the 2.4 um and 9.4 um scans and compared inked with bare papyrus, first at any thickness, then at equal thickness, then across the border of the stroke.

**What came out:** Ink is a thin brightening within the outermost few um of the written face: +4.2 grey at 5 um depth, nothing at the other face. The extra thickness and the extra brightness deep under strokes are mostly the place the strokes sit on, not ink. Across the stroke border the skin steps by +1.11 grey and the deep layers by +.04.

**Numbers:**

- ink less bare 5 um under the written face, grey: **+4.2** +-.6
- step across the stroke border in the skin, grey: **+1.11** [.68, 1.58]
- step across the border in the deep layers, grey: **+.04** [-.44, .55]
- sheet thickness step at the border in the fine scan, um: **-.63** +-1.02

**Told with it:** Several of our own earlier figures (a mass of .24 mg/cm2; ink adding matter through the whole sheet) were taken back.

**Take away:** Compare inked and bare columns at equal thickness and across the stroke border, or you measure where writing sits instead of what ink is.

**Later:** The line that ink adds matter through the whole sheet was withdrawn on 26 December.

**Programs:** [inkphysics/surf.py](programs/inkphysics/surf.py) (grey by depth under the surface); [inkphysics/t19_match.py](programs/inkphysics/t19_match.py) (ink against bare at equal thickness); [inkphysics/edge24.py](programs/inkphysics/edge24.py) (step across the stroke border); [inkphysics/thick24.py](programs/inkphysics/thick24.py) (thickness at the border in the fine scan)

---

<a id="calculated-film-look"></a>

## 4.32 Does a calculated film give real ink its look?

*Calculated ink · 24 December 2026 · worked · first look*

**We asked:** We wanted to know whether a thin film calculated from physics and passed through the scanner model shows the same marks as real ink in the coarse scan.

**What we did:** A film was added just inside the written face of bare PHerc 0139 papyrus and put through the filter measured between scans. Its look was compared with real ink on 42 numbers (grey, texture and likeness of neighbouring layers).

**What came out:** A film 1 px inside the face gave the sign real ink has, neighbouring layers less alike, by itself; likeness of the two looks was +.77 to +.82, against +.25 for the same film laid on the face. Carrying the real ink seen in the 2.4 um scan into the coarse scan reproduced its whole look.

**Numbers:**

- likeness of calculated and real look, film inside the face: **+.77 to +.82**
- ink carried from the fine scan against real ink, textures: **equal within .02 to .05**

**Told with it:** Development on open labels of one scroll; the depth and amount were chosen by looking.

**Take away:** Where the film lies matters more than how it looks on top: inside the face, not on it.

**Programs:** [inkphysics/ink.py](programs/inkphysics/ink.py) (the first calculated-ink generator); [inkphysics/t25_carry.py](programs/inkphysics/t25_carry.py) (carries fine-scan ink into the coarse look)

---

<a id="first-calculated-film-teaching"></a>

## 4.33 Finding a film that teaches, by trying forms

*Teaching test · 24 December 2026 · worked · first look*

**We asked:** We wanted to know whether a simple reader taught only on calculated ink reads real ink, and which film form does best.

**What we did:** A linear rule on 42 numbers of the scan was taught with calculated strokes and their bare twins and judged on real ink of windows of PHerc 0139 from windings not in the lesson. Film depth, weight, patchiness, filling of hollows and hiding of fibres were changed.

**What came out:** The first plain film brought 21 % of what real ink brings, later ones 58 % and then 84 to 87 %. Wrong physics taught worse: three times the thickness 73 %, film on the other face 17 %. Guessing is 0 %.

**Numbers:**

- first plain film, share of what real ink teaches: **21 %**
- even film 1 px inside the face: **84 %** [80, 89]
- film three times as thick / without phase contrast: **73 % / 79 %** [66, 79] / [74, 84]

**Told with it:** Development on open labels: the form was chosen by the score itself.

**Take away:** Treat such a climb as tuning; only the filed run on fresh labels counts.

**Later:** The filed runs that followed are told in the record on calculated ink as a teacher.

**Programs:** [inkphysics/bench.py](programs/inkphysics/bench.py) (teaches and judges the linear rule); [inkphysics/ink.py](programs/inkphysics/ink.py) (calculates the film)

---

<a id="small-picture-net-fails"></a>

## 4.34 A small picture net does not learn calculated ink

*Teaching test · 24 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether a reader that sees the picture itself, not 42 numbers, learns from calculated ink.

**What we did:** A net of 107,105 weights was taught with calculated ink from two generators and judged on real ink of PHerc 0139, first on open windows, then once on fresh labels.

**What came out:** On open windows the second generator reached 95 % of real ink. On fresh labels the first generator reached 38 %, the second 82 % and a film built from fine-scan measurements 44 %; our bar was 90 %, so all failed. The same lesson turned upside down read at guessing.

**Numbers:**

- second generator on fresh labels, share of real: **82 %** [57, 113]
- first generator on fresh labels: **38 %** [24, 53]
- film measured in the fine scan: **44 %** [29, 61]
- open-window figure that did not repeat: **95 %** [64, 128]

**Told with it:** Small nets on one scroll; the score of such a net also depends much on where the strokes lie.

**Take away:** A development figure from 60 windows did not survive fresh labels.

**Later:** A later look found that the place alone, with no ink, teaches such a net about .84 of what real ink teaches.

**Programs:** [inkphysics/net.py](programs/inkphysics/net.py) (the small picture net); [inkphysics/net_lesson.py](programs/inkphysics/net_lesson.py) (builds its lessons); [inkphysics/final_up.py](programs/inkphysics/final_up.py) (the one count on fresh labels)

---

<a id="place-alone-teaches"></a>

## 4.35 The place alone teaches almost like real ink

*Measuring tool · 24 December 2026 · worked · first look*

**We asked:** We wanted to know how much of what a reader learns from real ink is the kind of papyrus the writing sits on.

**What we did:** A rule was built on the inner numbers of four small nets from bare papyrus weighted by four shape numbers (thickness and holes), with no ink at all. We also predicted a real-taught net's answer from the sheet shape alone.

**What came out:** The place with no ink taught .84 of what real ink teaches. A quarter of a real-taught net's answer (24 and 30 %) followed the shape, against about a tenth for nets taught on calculated ink. On another scroll, 0841, the same habit of place did not carry over.

**Numbers:**

- share of real teaching from place alone, small picture nets: **.84**
- part of a real-taught net answer foretold by sheet shape: **24 %, 30 %** [.11, .20] of .66
- place alone on PHerc 0841, linear rule: **.08**

**Told with it:** Development on labels already open; the place rule is a crude one.

**Take away:** Every teaching test with made ink needs a control with the same places and no ink.

**Programs:** [inkphysics/t57_teach.py](programs/inkphysics/t57_teach.py) (quick measure of what a lesson teaches); [inkphysics/place_part.py](programs/inkphysics/place_part.py) (how much of an answer is the place); [inkphysics/d2_new.py](programs/inkphysics/d2_new.py) (the same on two other scrolls)

---

<a id="how-thin-ink-could-be-read"></a>

## 4.36 How little ink could this scan show at best

*Measuring tool · 24 December 2026 to 25 December 2026 · not shown · first look*

**We asked:** We wanted to know whether the scan itself or the readers limit what can be read.

**What we did:** For the calculated film we computed, from the measured mean and spread of bare papyrus, how well the best possible reader could tell ink from none. Later, by hand, how much soot a stroke or letter needs.

**What came out:** With the full film the best reader would rank a stroke, a letter and a line right every time, and with a quarter of it a stroke .80 of the time (.50 guessing); our best linear reader got .69 a cell. By hand, one stroke read by brightness alone needs about six times the soot of the 0139 ink (.99 of pairs).

**Numbers:**

- best possible reader, quarter strength, one stroke: **.80**
- best linear reader then: **.69 a cell**
- soot a stroke needs: **about six times for .99; about ten if patchy**

**Told with it:** A calculation that assumes random papyrus texture and the calculated ink; real papyrus is not random, so the true limit is worse. It was not tested.

**Take away:** Such a ceiling leaves out what a net might hear that the sum does not, so it is no law.

**Later:** We wrote later that the ceiling of the first calculation is no law.

**Programs:** [inkphysics/limit.py](programs/inkphysics/limit.py) (the best-reader calculation)

---

<a id="ink-spot-size-and-strength"></a>

## 4.37 Ink comes in spots of uneven strength

*What ink does · 24 December 2026 · worked · first look*

**We asked:** We wanted to know whether ink covers a stroke evenly or in patches, and how strong the patches are.

**What we did:** On 26 patches of PHerc 0139 in the 2.4 um scan we measured how the extra grey under the face varies with distance inside strokes, against sham strokes on bare papyrus, and fitted histograms.

**What came out:** Ink's strength changes from spot to spot, half gone at about 150 um, with one broad hump: a thin film nearly everywhere in the stroke with strongly varying strength. Full smooth skin on a small share of the stroke was excluded (misfit 461 against 2.3 for 12 numbers).

**Numbers:**

- best mix of added grey and share of the stroke: **+5.0 grey on .74**
- misfit of a full skin on .12 of the area: **461**

**Told with it:** One scroll, 26 patches. By eye, other patches showed large even bright plates, which fit the same numbers.

**Take away:** Do not lay ink all-or-nothing; give each spot its own strength.

**Programs:** [inkphysics/t47_spots.py](programs/inkphysics/t47_spots.py) (covariance of added grey with distance); [inkphysics/t48_tail.py](programs/inkphysics/t48_tail.py) (histogram of added grey)

---

<a id="film-measured-in-fine-scan"></a>

## 4.38 A film fitted to the fine scan

*Calculated ink · 24 December 2026 · worked in part · first look*

**We asked:** We wanted an ink whose numbers all come from measuring real ink in the 2.4 um scan, not from scores.

**What we did:** Film parameters (depth, thickness, strength, spot size, own pattern, how it follows the surface) were set on a few patches of PHerc 0139 and checked on four that took no part. 42 marks of real ink were compared.

**What came out:** The frozen film was within two errors of real ink on 34 of 42 marks, and on 13 of 14 marks it was never set on. It missed others (spots too blob-like, too much in hollows), and the strong reader hardly answered to it.

**Numbers:**

- marks within two errors, patches not used for setting: **34 of 42**
- film thickness and depth: **7 um, middle 8.5 um under the face**
- marks never set on, within two errors: **13 of 14**

**Told with it:** About a dozen tries on a few patches; a second reader of our work said 34 of 42 is a miss, not a fit.

**Take away:** Matching the averages of real ink's skin does not make a strong reader say ink.

**Later:** As a lesson this film was weaker than the tuned recipes: 88 %, 96 % and 44 % on fresh labels.

**Programs:** [inkphysics/t52_fit.py](programs/inkphysics/t52_fit.py) (fits the film in the fine scan); [inkphysics/t54_layers.py](programs/inkphysics/t54_layers.py) (checks marks it was not set on); [inkphysics/fineink.py](programs/inkphysics/fineink.py) (lays ink into the fine scan)

---

<a id="smooth-skin-wins-strong-reader"></a>

## 4.39 A smooth skin makes the strong reader say ink

*What readers see · 24 December 2026 · worked in part · withdrawn*

**We asked:** We wanted to know whether the reader that won the First Letters prize takes ink calculated in finely scanned papyrus for real ink.

**What we did:** An even skin that levels the face was added in the 2.4 um papyrus, only its change was carried through the scanner filter and added to the real 9.4 um scan, on windings the reader never learned. Controls: other face, no phase contrast, skin only as dense as papyrus, smoothing without matter.

**What came out:** Full skin moved the reader by +2.42 log odds over untouched papyrus, more than real ink (+1.89); half cover +1.35; the older film +.09. Other face and no phase contrast gave about nothing. At real ink's measured amount the reader gave only a third to two fifths of its answer to real ink.

**Numbers:**

- full skin, nine patches, log odds: **+2.42** [1.90, 2.94]
- real ink, same patches: **+1.89** [1.20, 2.51]
- same ink on the other face, mean of six patches: **-.08**
- share of the area .16 in small spots: **+.63**

**Told with it:** Smoothing without any matter already moved the reader; our first measure of how much of real ink is that smooth was too low a dose for the effect.

**Take away:** A strong answer to a made stroke proves little: ask at the amount real ink has, and beside smoothing without ink.

**Later:** A later page found this reader also answers to mere smoothness and torn plates, so its answer is no judge of ink.

**Programs:** [inkphysics/winfine.py](programs/inkphysics/winfine.py) (fine-scan ink put to the strong reader); [inkphysics/windose.py](programs/inkphysics/windose.py) (dose of skin against the answer); [inkphysics/winner.py](programs/inkphysics/winner.py) (calculated film put to the strong reader)

---

<a id="which-part-of-real-ink-the-net-reads"></a>

## 4.40 Which waves and depths the strong reader uses

*What readers see · 24 December 2026 · worked in part · first look*

**We asked:** We wanted to know which part of real ink carries the strong reader's answer.

**What we did:** We removed one band of pattern sizes at a time, smoothed layers at or beside the written face, and moved parts of real ink's skin onto bare papyrus, on PHerc 0139 windings the reader never learned.

**What came out:** Removing any band under 10 px cost real ink little; smoothing the layers at the written face took nearly all of the answer. The part moved over that carried the answer was a pattern of about 6 to 20 px waves inside the face; its mean or slow part did not.

**Numbers:**

- real ink answer after removing one band at a time (from +1.68): **+1.30 to +1.74**
- layers at the written face made smooth, real ink: **-.07**
- fine pattern under 3 px of real skin laid on bare papyrus (bare -1.41): **+.32**

**Told with it:** One to three crops for several steps.

**Take away:** The reader's cue is at the face and in the shape of the pattern, not in brightness.

**Programs:** [inkphysics/winband.py](programs/inkphysics/winband.py) (removes one wave band at a time); [inkphysics/trans2.py](programs/inkphysics/trans2.py) (moves parts of real ink skin)

---

<a id="loose-fibres-pressed-down"></a>

## 4.41 Does ink press loose fibres into the papyrus?

*What ink does · 24 December 2026 · worked in part · first look*

**We asked:** We wanted to know whether readers taught on real ink react to loose fibres being pressed down, not only to added matter.

**What we did:** On bare PHerc 0139 papyrus we removed or sank the loose matter standing out of the face, with and without a calculated film, and asked four small nets taught on real ink; then taught small picture nets with the result.

**What came out:** Pressing fibres down raised the answer of the nets as much as or more than adding the film. A film that also presses fibres taught a small picture net .611 and .615, 86 and 89 % of real ink, but at amounts twice what the fine scan shows.

**Numbers:**

- fibres sunk all the way, matter kept: answer of nets: **+.330**
- film with added matter, same nets: **+.146**
- picture nets taught with film plus clearing, share of real: **86 and 89 %**

**Told with it:** Development on a few dozen strokes; the larger amounts do not fit the fine scan.

**Take away:** Changing the surface can do what adding ink does, so a reader may be reading relief.

**Later:** Checked against the fine scan, a clearing of only about a tenth is allowed, not proven.

**Programs:** [inkphysics/scan.py](programs/inkphysics/scan.py) (tries forms of ink on real-taught nets); [inkphysics/scan2.py](programs/inkphysics/scan2.py) (the wet-papyrus forms); [inkphysics/net_lesson4.py](programs/inkphysics/net_lesson4.py) (lesson with film plus clearing)

---

<a id="face-finding-fault"></a>

## 4.42 A face finder ran into the neighbouring sheet

*Measuring tool · 24 December 2026 · worked · first look*

**We asked:** We wanted to know why calculated ink taught worse on rolls with crowded sheets.

**What we did:** We compared the depth where real ink and made ink change the scan on PHerc 0009B and 0841, and replaced a fixed grey threshold for the sheet face with a point half way between the sheet's peak and the dip beside it.

**What came out:** With the fixed threshold the made ink sat two to four layers too high, at the neighbouring sheet. The half-way face raised the share on 0009B from .76 to .82; on 0841 it was mixed (.69 to .66, plates .73 to .75). Smoothing the face ruined the lesson.

**Numbers:**

- PHerc 0009B, range of masses, share of real before and after: **.76 -> .82** [.79, .86]
- smoothed face or one height: **.04 to .35**

**Told with it:** Found with development labels in view. The same fault, a fixed grey face, was still in another lab's maker on 27 December.

**Take away:** Find the face of each sheet by its own greys; a single threshold fails where sheets touch.

**Programs:** [inkphysics/face2.py](programs/inkphysics/face2.py) (the half-way face finder); [inkphysics/where.py](programs/inkphysics/where.py) (height of ink effect against the found face); [inkphysics/d2_face.py](programs/inkphysics/d2_face.py) (share of real for each face and depth)

---

<a id="best-reader-judge-blind"></a>

## 4.43 On a scroll it knows, nothing can be shown

*Measuring tool · 24 December 2026 · test was faulty · counted once*

**We asked:** We wanted to know whether calculated strokes teach something to the inner numbers of the best reader.

**What we did:** Three filed questions on the winner's final net on PHerc 0139: a rule on its inner numbers taught by strokes; giving the ink's surface coupling back; and averaging four turns.

**What came out:** The first gate failed: even real ink's rule added nothing to the net (+.0023), so there was no word on calculated ink. Taking the ink away damped bare papyrus as much as ink, and the four-turn average showed nothing.

**Numbers:**

- real-ink rule added to the net, pairs ranked right: **+.0023** [-.0019, +.0065]
- the net alone: **.9350** [.910, .956]
- take-away: ink and bare fell alike: **1.83 and 1.83**

**Told with it:** The net already reads this scroll near its ceiling. A fault in which windows were left out was found the same evening and mended.

**Take away:** Check first that real ink can move your judge at all.

**Later:** A recount with the windings handled right changed no word.

**Programs:** [inkphysics/judge2.py](programs/inkphysics/judge2.py) (rule on inner numbers); [inkphysics/judge_take.py](programs/inkphysics/judge_take.py) (the take-the-ink-away test); [inkphysics/test_judges.py](programs/inkphysics/test_judges.py) (planted cases for both judges)

---

<a id="reader-answer-not-following-skin"></a>

## 4.44 The reader answers most where the skin is faint

*What readers see · 24 December 2026 · not shown · first look*

**We asked:** We wanted to know whether the strong reader's answer to real ink grows with the amount of bright skin measured in the fine scan.

**What we did:** For nine crops of PHerc 0139 the measured share of bright skin was compared with the reader's answer to real ink; the reader's map was then laid beside the 2.4 um scan.

**What came out:** They did not go together (likeness -.2). Inside the reader's ink the layer just outside the face was darker and smoother and the wood grain faded.

**Numbers:**

- likeness of the answer and the measured skin: **-.2**
- answer in crops with faint skin against strong skin, log odds: **2.6 to 3.4 against 1.6 and .9**

**Told with it:** Nine crops; the measure per crop is noisy.

**Take away:** A strong reader may see something beside the thing you can measure.

**Programs:** [inkphysics/windose.py](programs/inkphysics/windose.py) (dose per crop); [inkphysics/view9.py](programs/inkphysics/view9.py) (reader map beside the fine scan)

---

<a id="ink-in-the-hollows"></a>

## 4.45 Should calculated ink fill the hollows?

*Calculated ink · 24 December 2026 · did not work · first look*

**We asked:** Fine-scan measurements suggested ink lies thicker in hollows; we wanted to know whether a film built that way teaches better.

**What we did:** Relief under ink and the skin grey on ridges and hollows were measured on 27 patches of PHerc 0139; films with no, half or all of their mass in hollows taught a linear reader.

**What came out:** About .45 (+-.3) of the film seemed to seek hollows, and filling them gave the right look. As a lesson it was worse: 68 % and 55 % of real ink with half or all in hollows, against 84 % for an even film.

**Numbers:**

- share of film seeking hollows: **about .45** +-.3
- lesson with half / all in hollows: **68 / 55 %**

**Told with it:** Development on open labels.

**Take away:** A mark that improves the look can still teach worse.

**Programs:** [inkphysics/t31_groove.py](programs/inkphysics/t31_groove.py) (ridges and hollows under ink); [inkphysics/bench.py](programs/inkphysics/bench.py) (teaches and judges)

---

<a id="soot-or-cut"></a>

## 4.46 Is the split between layers from soot or pressure?

*What ink does · 25 December 2026 · not shown · counted once*

**We asked:** Writing may press the papyrus as a pencil does; we wanted to know whether the unlikeness of neighbouring layers under ink follows the amount of soot.

**What we did:** On 25 pieces of 16 windings of PHerc 0139 the inked places were sorted into pale, middle and dark by brightness, and the split between layers 3 and 9 um deep was compared. Planted cases came first.

**What came out:** Can't tell. The pale third had -.088, the dark third -.157; the filed word needed more than the data gave. Seen afterwards, about a fifth of the soot goes with a bit over half of the split.

**Numbers:**

- split between layers, inked less bare: pale, middle, dark: **-.088, -.130, -.157** +-.021, +-.024, +-.031
- pale less bar x dark, 90 %: **neither word** -.033 to +.049

**Told with it:** Sorting by brightness also sorts noise. A first attempt to look for gaps in the letters could not tell either.

**Take away:** Pale ink already splits the layers much: whatever does it is not proportional to the soot.

**Programs:** [inkphysics/gaps3.py](programs/inkphysics/gaps3.py) (the soot sorting test); [inkphysics/gaps1.py](programs/inkphysics/gaps1.py) (looks for gaps in letter outlines)

---

<a id="fibre-lines-hidden-under-ink"></a>

## 4.47 Real ink hides about four fibre lines in ten

*What ink does · 25 December 2026 · worked · withdrawn*

**We asked:** We wanted to know what real ink does to the direction of the fine pattern in the coarse scan.

**What we did:** On PHerc 0139 we compared the strength of waves across and along the horizontal fibres under ink and on bare papyrus through the same outlines, depth by depth.

**What came out:** The strength of the pattern is unchanged. The share with fibre direction falls at the face by 42 % (60 and 50 % in one half of the windings, 26 and 22 % in the other) and not measurably deeper than 2 px.

**Numbers:**

- fibre lines taken away at the very face: **42 %** 35 to 55 % over three ways of counting
- the two halves of the windings: **60 and 50 % against 26 and 22 %**

**Told with it:** Earlier figures of about half and 55 % used unequal or lossy outlines. It varies much from winding to winding.

**Take away:** Say about four in ten at the very face, and very different from winding to winding.

**Later:** Two earlier ways of counting were corrected on the same night.

**Programs:** [inkphysics/form3.py](programs/inkphysics/form3.py) (two-point numbers through equal outlines); [inkphysics/form2.py](programs/inkphysics/form2.py) (first version, unequal outlines)

---

<a id="two-point-statistics-do-not-make-ink"></a>

## 4.48 Right statistics alone do not make ink

*What readers see · 25 December 2026 · did not work · counted twice*

**We asked:** We wanted to know whether a pattern drawn by lot with all of real ink's pairwise statistics makes the strong reader say ink.

**What we did:** Patterns with ink's strengths, directions and depth links were laid on bare PHerc 0139 papyrus in 19 stroke outlines, against real strokes' own fine pattern and against bare patterns. Read once by the final net on windings it never met.

**What came out:** Lot patterns with ink's statistics gave .02 of real ink's answer (1 = all). The real strokes' own fine pattern moved over gave .43. All patterns without ink stayed quiet.

**Numbers:**

- pattern by lot with all of ink's two-point statistics, share of real ink's answer: **.02 of real** [.00, .05]
- the real stroke's own fine pattern: **.43** [.25, .59]

**Told with it:** 19 strokes, one reader, one scroll.

**Take away:** No ink whose pattern is a random field with the right averages will win this reader; it reads the picture.

**Programs:** [inkphysics/form3.py](programs/inkphysics/form3.py) (builds the lot patterns and counts); [inkphysics/form3_shares.py](programs/inkphysics/form3_shares.py) (shares of real ink's answer)

---

<a id="false-friends-bare-papyrus"></a>

## 4.49 Bare papyrus the strong reader takes for ink

*What readers see · 25 December 2026 · worked in part · counted once*

**We asked:** We wanted to know what the bare places the winner's reader takes for ink have in common with each other and with real ink.

**What we did:** On 397 bare pieces of PHerc 0139 from windings it never learned, spots over its bar were collected; 74 plain numbers and then one fixed measure were compared between false spots, loud true spots and quiet papyrus on an unread half.

**What came out:** False and true loud spots both had a slightly brighter skin than quiet papyrus (false .76, true .66; .50 = no difference). None of the higher-order numbers separated them. They lay no nearer to drawn ink than other pieces.

**Numbers:**

- false spots above quiet, unread half: **.76** [.66, .86]
- true above false: **.37** [.20, .54]
- how much of the area of bare papyrus it takes for ink: **4.7 %**

**Told with it:** 25 false and 35 true spots. Drawn labels come from nets, so some false spots may be unlabelled ink.

**Take away:** A brighter skin is shared by ink and by false alarms; brightness alone cannot separate them.

**Programs:** [inkphysics/form4_scan.py](programs/inkphysics/form4_scan.py) (reads bare pieces); [inkphysics/friends6.py](programs/inkphysics/friends6.py) (where the false spots lie); [inkphysics/battery8.py](programs/inkphysics/battery8.py) (74 plain numbers); [inkphysics/cover9_shut.py](programs/inkphysics/cover9_shut.py) (the one look on the unread half)

---

<a id="friends-in-the-fine-scan"></a>

## 4.50 Three false ink spots seen in the fine scan

*What readers see · 25 December 2026 · not shown · withdrawn*

**We asked:** We wanted to see what lies, in the 2.4 um scan, under bare places the reader calls ink.

**What we did:** Three loud bare pieces were compared with nine inked patches of the same patches of PHerc 0139: matter near the face and deeper, relief, stripes.

**What came out:** Real ink added matter in the skin (+3.84 grey) but little deeper (+1.17). The three false spots were dense all through and their faces flatter by 2.1 um.

**Numbers:**

- real ink, 3 to 12 um under the face, grey: **+3.84** +-.91
- false spots, face flatter by: **2.1 um**

**Told with it:** Three spots, a look, no proof. The real-ink column used outlines that lay beside the ink.

**Take away:** Dense flat papyrus is one kind of false alarm, not shown to be the only one.

**Later:** With mended outlines real ink was denser at the skin by +3.1 grey and the three spots as before.

**Programs:** [inkphysics/friend13.py](programs/inkphysics/friend13.py) (the first look); [inkphysics/friend22.py](programs/inkphysics/friend22.py) (the mended look)

---

<a id="net-wants-top-texture"></a>

## 4.51 The strong reader reads the top 25 um

*What readers see · 25 December 2026 · worked · counted once*

**We asked:** We wanted to know what in the picture carries the reader's answer to real strokes.

**What we did:** On 19 real strokes and 11 false spots, windings the reader never met, we bent the depth in waves, moved the fine pattern, exchanged bright and dark, mixed in bare papyrus and separated top from body. Read once each.

**What came out:** Only the top, to about 25 um under the face, mattered (.72 of the pattern's work kept with the top alone, -.07 with the body alone). Bright and dark exchanged kept .58; sliding it 6 px kept .81; mixing .6 own with .8 bare pattern left .14. Short wavy depth hurt more than long. No step told real ink from false spots.

**Numbers:**

- only its top own, strokes: share of the work left: **.72** [.49, .83]
- bright and dark exchanged: **.58** [.32, .79]
- own .6 with bare .8: **.14**
- strokes that work on new papyrus: **4 of 19**

**Told with it:** One reader, 19 strokes; only large differences between strokes and false spots could be seen.

**Take away:** What this reader calls ink is a local texture of the outermost 25 um, bright or dark, wherever it lies.

**Programs:** [inkphysics/form4.py](programs/inkphysics/form4.py) (wavy depth and moved patterns); [inkphysics/form5.py](programs/inkphysics/form5.py) (takes the pattern apart)

---

<a id="own-papyrus-hidden-claim-withdrawn"></a>

## 4.52 Does calculated ink fail because papyrus shows through?

*What readers see · 25 December 2026 · did not work · withdrawn*

**We asked:** We wanted to know whether calculated ink fails because it lets the papyrus pattern show through.

**What we did:** We measured how much of the pattern predicted from deeper planes is still found in the skin under real loud ink, under our film and on bare papyrus.

**What came out:** Real loud ink leaves about three quarters of the predicted pattern in place (.66 of .87), our film .73. So showing through is not why it fails. The claim was taken back.

**Numbers:**

- found again: quiet bare papyrus, false spots: **.87, .53**
- our film: **.73**

**Told with it:** Development on an open half of windows.

**Take away:** Test an explanation on real ink before telling it.

**Later:** The claim was withdrawn eighteen minutes of work later.

**Programs:** [inkphysics/trait7.py](programs/inkphysics/trait7.py) (how much of the foretold pattern is left)

---

<a id="twenty-nine-forms-of-ink"></a>

## 4.53 Which physical form of ink does the reader hear?

*Calculated ink · 25 December 2026 · worked in part · counted once*

**We asked:** We wanted to know which of many physical forms of ink the best reader answers to, among those that keep real ink's marks.

**What we did:** 29 forms (plates, blisters, clouds, spots, cracks) and two older films were held to five marks of real ink without any net; the reader chose among them on half of the places and was asked once on the other half of PHerc 0139.

**What came out:** The winner, a 10 um film cut into plates by cracks, gave .61 of real ink's answer on fresh places, seven times the older film (.08). But on those places it lost one of real ink's marks, so the word is NOT KNOWN.

**Numbers:**

- winner on places that chose nothing, share of real ink answer: **.61** [.21, .92]
- older film: **.08** [.03, .12]
- forms keeping the marks: **5 of 29**

**Told with it:** 6 windows judged; the reader also answers to 45 of 397 bare pieces.

**Take away:** The reader hears plates with cracks far better than smooth films, but loudness is not likeness.

**Programs:** [inkphysics/forms10.py](programs/inkphysics/forms10.py) (builds the forms and holds them to the marks); [inkphysics/choose10.py](programs/inkphysics/choose10.py) (choice on one half, one look on the other)

---

<a id="relief-or-density"></a>

## 4.54 Does the reader hear ink's relief or density?

*What readers see · 25 December 2026 to 26 December 2026 · worked · counted twice*

**We asked:** We wanted to know whether the best reader hears where the matter ends (relief) or how dense it is (density).

**What we did:** In the 2.4 um scan the top 25 um of real strokes of PHerc 0139 were given bare papyrus' relief, density or both; the skin was also moved onto bare papyrus. Read once, then recounted after outlines that lay beside the ink were mended.

**What came out:** Mixed. On the 13 strokes we ship with ink-lookalikes, a stroke that kept only the relief of its skin kept .51 of the answer, one that kept only the density .13. The whole skin of real ink, laid on other papyrus, kept .41, and a wholly even skin without any ink drew .80. Over all 18 strokes: .45, .18, .51 and .84. So hearing the relief is not hearing ink.

**Numbers:**

- 13 strokes: only the density of the skin kept: **.13** [.06, .22]
- 13 strokes: whole skin of real ink on other papyrus: **.41** [.22, .63]
- 13 strokes: a wholly even skin without ink: **.80** [.51, 1.18]
- kept with ink relief, strange density: **.45** [.30, .60]
- real skin on strange papyrus: **.51** [.31, .78]
- first count, outlines beside the ink: **.44 and .22**

**Told with it:** The first count used outlines that lay only .74 on the ink; the mended numbers replace it.

**Take away:** Real ink loses about half of its voice when cut out and moved; made ink on the host's own papyrus is not bound by that.

**Later:** An earlier line that half is all any ink can bring on strange papyrus was withdrawn.

**Programs:** [inkphysics/skin11.py](programs/inkphysics/skin11.py) (first cut of the arms); [inkphysics/skin22.py](programs/inkphysics/skin22.py) (mended outlines and recount)

---

<a id="smoothness-is-ink-to-the-reader"></a>

## 4.55 Smoothed bare papyrus passes for ink

*What readers see · 25 December 2026 to 26 December 2026 · worked · counted twice*

**We asked:** We wanted to know whether the best reader takes mere evenness in a stroke's outline for ink.

**What we did:** Bare PHerc 0139 papyrus was made even inside stroke outlines, with no matter added, fully or only as much as real ink evens it. The count was repeated after the outlines were mended.

**What came out:** A wholly even patch without any matter drew .77 of what the skin of real ink draws (13 strokes; .85 over all 18). Only as even as real ink leaves it, it drew .00 (.01 over all 18). So evenness is a false friend, but it isn't why the reader hears real ink.

**Numbers:**

- 13 strokes: bare papyrus made wholly even: **.77** [.49, 1.13]
- wholly even patch, share of ink skin gap: **.85** [.57, 1.12]
- value from the faulty first count: **1.28** [.90, 1.88]

**Told with it:** The first figure, more than ink's own skin, came from wrong outlines and fell.

**Take away:** A reader answers to strong smoothing that real papyrus never shows; include it as a control.

**Later:** The mended numbers replace 1.28.

**Programs:** [inkphysics/smooth12.py](programs/inkphysics/smooth12.py) (makes the even patches); [inkphysics/smooth22.py](programs/inkphysics/smooth22.py) (mended recount)
