# 5. Mixed ink, and lessons with made ink

22 to 28 December 2026. Real ink cut, joined, dressed or moved onto other papyrus, and the first large lesson with made ink.

| | Test | Kind | Outcome |
|---|---|---|---|
| 5.1 | [Does moved real ink teach a small reader?](#moved-ink-ranking-test) | teaching test | worked in part |
| 5.2 | [Does a coarser scan hide the ink's fine detail?](#same-letters-two-scans) | what ink does | not shown |
| 5.3 | [Would ink stand out better on PHerc 0211's papyrus?](#ink-visibility-on-quieter-papyrus) | measuring tool | test was faulty |
| 5.4 | [Where do readers see ink in 0139 letters?](#readers-on-0139-pasted-letters) | what readers see | not shown |
| 5.5 | [Joining new letters out of real ink pieces](#new-letters-from-ink-pieces) | mixed ink | worked in part |
| 5.6 | [A maker that lays real letters during training](#live-maker-of-moved-letters) | mixed ink | built, never tested |
| 5.7 | [Whole real letters moved, with bare twins, as food](#moved-real-ink-with-twins) | mixed ink | built, never tested |
| 5.8 | [Dressing another scroll's strokes to fit a new one](#other-scrolls-ink-dressed) | mixed ink | did not work |
| 5.9 | [Do moved and quilted strokes pass as ink?](#moved-and-quilted-strokes-checked) | what readers see | worked in part |
| 5.10 | [Does made ink teach the winner's net?](#made-ink-teaching-second-count) | teaching test | not shown |
| 5.11 | [Thin film and smooth spots teach a rule](#made-ink-teaching-third-count) | teaching test | worked in part |
| 5.12 | [A large lesson with made ink on unseen rolls](#big-lesson-with-made-ink) | teaching test | worked in part |
| 5.13 | [The tool in mixed-ink/: does a good reader see laid ink?](#painted-ink-tool-read-by-winner) | what readers see | worked in part |
| 5.14 | [First look: do rebuilt strokes teach a small reader?](#painted-ink-first-teaching-look) | teaching test | worked in part |
| 5.15 | [For comparison: 64 times more real letters](#many-more-real-letters) | teaching test | worked in part |
| 5.16 | [For comparison: straight labels and a bigger reader](#straight-labels-and-bigger-reader) | teaching test | worked in part |
| 5.17 | [A letter finder taught on made-up lessons](#letter-reader-taught-on-made-up-letters) | teaching test | did not work |

The programs lie in `programs/` (those named below, and what they import) and `more-programs/` (all others of these days). They are our working files with paths and names of people taken out, so they show how a thing was done but don't run as they stand.

---

<a id="moved-ink-ranking-test"></a>

## 5.1 Does moved real ink teach a small reader?

*Teaching test · 22 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether a small ink reader learns from real PHerc 0139 ink cut out and laid on other papyrus, each piece beside an ink-free twin.

**What we did:** Real 0139 strokes were moved onto other bare 0139 papyrus that was processed to look like PHerc 0211 papyrus. The partner of each was a bare patch moved in the same way. A small public reader trained 1,000 steps on these pairs, another on pairs without ink, and both were scored on 320 new cuts of the same 242 training letters.

**What came out:** The trained reader put moved ink above its bare twin in .622 of pairs [.559, .680], against .550 before training and .509 after training without ink (.5 = guessing). The gain over the start reader was +.072 [+.031, +.114]. Against a second bare twin stored in the same file it was +.041 [-.037, +.125].

**Numbers:**

- pairs won on 0211-like papyrus after training with moved ink: **.622** [.559, .680]
- the same before training: **.550** [.500, .597]
- gain over the start reader: **+.072** [+.031, +.114]
- gain against the second bare twin (looked at after the result): **+.041** [-.037, +.125]

**Told with it:** Only the letters it trained on were scored, so finding new letters is not shown. The gain sits in pairs where the ink patch is also the brighter one, and the reader is not shown to beat plain brightness.

**Take away:** Test a teaching gain against two different bare twins and against brightness alone before believing it.

**Programs:** [ink0211/r0211d.py](programs/ink0211/r0211d.py) (trains a small reader on moved-ink pairs with straight labels); [ink0211/rank.py](programs/ink0211/rank.py) (counts how often moved ink ranks above its bare twin)

---

<a id="same-letters-two-scans"></a>

## 5.2 Does a coarser scan hide the ink's fine detail?

*What ink does · 22 December 2026 · not shown · counted twice*

**We asked:** We wanted to know what a scan with PHerc 0211's settings does to ink, using the same PHerc 0139 letters scanned twice.

**What we did:** PHerc 0139 was scanned at 9.362 um (0211's settings) and at 2.399 um. We lined the two up on the papyrus and measured the same letter outlines and bare spots in both. Separately, a blur-and-sharpen filter fitted on bare papyrus turned Paris 4 patches into 0139-like ones, and we measured how much of their ink's fine detail survived.

**What came out:** On 0139 the fine-detail contrast of letters (log ratio, layers 8-12; 0 = no difference from bare) was +.008 [-.090, +.104] even in the fine scan, so this pair could not answer. In the simulation Paris 4's detail kept .88 [.81, .93] of its strength.

**Numbers:**

- fine detail of 0139 letters in the fine scan, layers 8-12: **+.008** [-.090, +.104]
- share of Paris 4 fine detail kept through a simulated coarse scan: **.88** [.81, .93]
- share kept if the unexplained fine power is all noise (second look): **.59** [.56, .63]

**Told with it:** The simulation tried less noise than the second look measured; its fair range is .6 to .9. Detail finer than about 20 um was not looked at. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** A twin-scan comparison only works if the finer scan shows the thing you fear losing; check that first.

**Later:** An independent second look found that the simulation had too little noise and put the share kept between .6 and .9.

**Programs:** [ink0211/read_twin.py](programs/ink0211/read_twin.py) (measures the same letters in two scans); [ink0211/simscan.py](programs/ink0211/simscan.py) (filters Paris 4 patches into a coarse-scan look)

---

<a id="ink-visibility-on-quieter-papyrus"></a>

## 5.3 Would ink stand out better on PHerc 0211's papyrus?

*Measuring tool · 22 December 2026 · test was faulty · counted twice*

**We asked:** We wanted to know whether ink as strong as PHerc 0139's would be easier to measure on PHerc 0211's smoother papyrus.

**What we did:** Outlines of 242 clear 0139 letters were laid at random on bare papyrus of both scrolls. We measured how much such empty letter-sized spots differ from their surroundings by chance. No ink was laid and no reader was used.

**What came out:** The chance spread was 11.14 grey levels on 0139 and 5.45 on 0211. A second program then lined 0139's sheet up in depth, and in units of sheet contrast the difference could no longer be shown (.126 to .165 against .138). The claim that 0211 papyrus is half as noisy therefore failed.

**Numbers:**

- chance spread of bare spots on 0139, layers 5-7, grey: **11.14** [10.16, 12.23]
- the same on 0211: **5.45** [4.79, 5.86]
- 0139 after lining up its sheet, share of sheet contrast: **.165** [.151, .181]

**Told with it:** It measures noise only and says nothing about whether PHerc 0211 has ink. In grey levels 0211 is still calmer by 30 to 40 %, but its sheet contrast is lower too.

**Take away:** Before comparing papyrus noise between scrolls, line the sheet up in depth: a sheet that wanders between layers looks like noise.

**Later:** A second look withdrew the reading that 0211 papyrus is half as noisy.

**Programs:** [ink0211/noise0211.py](programs/ink0211/noise0211.py) (spread of letter-shaped empty spots on two scrolls)

---

<a id="readers-on-0139-pasted-letters"></a>

## 5.4 Where do readers see ink in 0139 letters?

*What readers see · 22 December 2026 · not shown · counted once*

**We asked:** We wanted to know in which layers and at which size of detail small readers see PHerc 0139's real letters, and whether our paint carried it.

**What we did:** For 120 letters we built crops from a nearby bare spot and laid on it parts of the real letter (all of it, only coarse, only fine, only upper or lower layers) or our paint. Each had a twin made from another bare spot. Four small readers that had not trained on these windows scored them.

**What came out:** Real letters ranked above bare spots nearby by +.100 [+.051, +.158] (rank units; 0 = no difference). The control failed: the bare twin of a moved letter was not shown to stay near zero (+.025 [-.023, +.076]), so no arm got a word.

**Numbers:**

- real letter minus nearby bare, rank: **+.100** [+.051, +.158]
- bare twin of the moved letter minus nearby bare: **+.025** [-.023, +.076]

**Told with it:** 120 letters at 21 places. The filed control asked the twin to stay within a quarter of the real effect on both sides, and the sample could not show that.

**Take away:** With faint ink, work out before the test whether the sample is large enough to pass its own controls.

**Programs:** [ink0211/seen139.py](programs/ink0211/seen139.py) (builds part-letter crops and scores small readers)

---

<a id="new-letters-from-ink-pieces"></a>

## 5.5 Joining new letters out of real ink pieces

*Mixed ink · 22 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether new letter shapes filled with pieces of real strokes look like real ink to readers, while the same joining without ink looks bare.

**What we did:** A new or existing outline on bare papyrus was filled with about 5 to 12 pieces of real Paris 4 strokes, all 17 layers as one block, copied pixel by pixel and at most mirrored, with soft seams. The twin used bare pieces joined the same way. Three small readers scored 120 previously used letters.

**What came out:** New outlines scored 91 % [81, 102] of what a moved real letter scores over its twin, and the twin itself scored 8 % [0, 16], not shown to be zero. With hard seams the ink-free twin scored 54 % [48, 61], and with smaller pieces 23 % [15, 31].

**Numbers:**

- new letter as share of a moved real letter: **91 %** [81, 102]
- its ink-free twin over bare papyrus: **8 %** [0, 16]
- ink-free twin when pieces butt with hard seams: **54 %** [48, 61]
- ink-free twin with smaller pieces: **23 %** [15, 31]

**Told with it:** A second try on the same letters with a changed maker. Pieces were wrongly rescaled by window brightness in all arms alike. It is real ink cut anew, and teaching was never tested. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Joins alone can read as ink, so every pasted patch needs a bare twin pasted the same way.

**Later:** A later note found the brightness rescaling of pieces to be wrong and replaced it with raw grey inside one scroll.

**Programs:** [endless/join2.py](programs/endless/join2.py) (fills an outline with small pieces of real strokes); [endless/see3.py](programs/endless/see3.py) (scores new letters and their bare twins with three readers)

---

<a id="live-maker-of-moved-letters"></a>

## 5.6 A maker that lays real letters during training

*Mixed ink · 22 December 2026 · built, never tested · first look*

**We asked:** We wanted a source of training pairs that lays real strokes on fresh bare papyrus at the moment the trainer asks, with a bare twin for each.

**What we did:** The program takes marks of real ink from public scrolls, lays each on another spot, and lays a twin from bare papyrus the same way. Nothing is stored but an index, and the crop number alone recreates the pair. It checks laid ink against the same marks in their own place, layer by layer.

**What came out:** The maker builds a pair in 46 ms on one processor core. Its second version laid 1,198 of 1,370 different marks in 6,000 crops. No reader has seen these letters, so whether they teach is unknown.

**Numbers:**

- time to make one pair on one core: **46 ms**
- different marks laid of 1,370 (versions 1 and 2): **1,084 and 1,198**
- laid ink minus twin by depth, version 2, grey: **+2.4 +4.9 +6.1 +1.3 -.4**

**Told with it:** All its ink also teaches as real letters elsewhere: new places, not new ink. A third version was left without tests.

**Take away:** Look at a sheet of the outlines before counting any check as passed: our first folders passed their checks while three quarters of the marks were blobs.

**Programs:** [million/live3/live.py](programs/million/live3/live.py) (lays real marks and bare twins inside the trainer); [million/child/childink.py](programs/million/child/childink.py) (stores pairs of whole strokes on new papyrus)

---

<a id="moved-real-ink-with-twins"></a>

## 5.7 Whole real letters moved, with bare twins, as food

*Mixed ink · 22 December 2026 · built, never tested · first look*

**We asked:** We wanted to know whether moved real ink teaches a reader, and then built such pairs as training food.

**What we did:** Whole marks of real ink from Paris 4, PHerc 0139 and PHerc 0500P2 were cut out and laid on other papyrus, each with a bare twin, and stored as training folders. The planned comparison training was cancelled before its first step.

**What came out:** The question has no answer. Among the faults found and mended: 32 % of the 0139 papyrus called bare had never been looked at by the labels, and 535 named pieces of ink were only 488 different ones.

**Numbers:**

- pairs and marks in the first Paris 4 folder: **850 pairs, 1,133 marks**
- share of "bare" 0139 papyrus that had never been read: **32 %**
- named ink pieces against different ones: **535 and 488**

**Told with it:** The folders were used in later training, but no comparison measures what they added. Part of this scroll was closed for a later test, and some of our tests touched it by mistake. Several pieces of PHerc 0500P2 show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Where a label map stops is not where ink stops: check which pixels were ever looked at before calling them bare.

**Programs:** [moveteach/food_whole.py](programs/moveteach/food_whole.py) (builds pairs of whole moved marks and bare twins); [moveteach/t_live.py](programs/moveteach/t_live.py) (cold test of the maker that lays marks during training)

---

<a id="other-scrolls-ink-dressed"></a>

## 5.8 Dressing another scroll's strokes to fit a new one

*Mixed ink · 23 December 2026 · did not work · counted once*

**We asked:** We wanted to know whether real strokes from other scrolls can be made to look like a target scroll's own, by matching them to its bare papyrus.

**What we did:** A transform measured on bare papyrus alone was applied to PHerc 0841 strokes to make them look like PHerc 0139, where the result could be checked (the aim was PHerc 0211). A detector then tried to tell dressed strokes from real moved ones. We tried several grey-curve versions on a development half.

**What came out:** The detector told dressed from real at .859 [.821, .893] on the judged half (bar .60, .5 = cannot tell), and the ink-free twins were told apart just as well. Real 0139 strokes are 5 to 7 grey steps brighter than their twins, dressed 0841 strokes darker. No later version was clearly better.

**Numbers:**

- detector, dressed against real, first try: **.859** [.821, .893]
- the same on the ink-free twins: **.859**
- brightness of real strokes over their twins, layers 3 to 9, grey steps: **5 to 7**
- development count for the judged version, ink and twin: **.96 and .94**

**Told with it:** One detector and one donor scroll with 8 or 9 windows. Two sets of real strokes of one scroll are themselves told apart at up to .81 when they come from different windows.

**Take away:** Matching bare papyrus does not carry over how ink itself differs between scrolls.

**Programs:** [dress/dress.py](programs/dress/dress.py) (maps a donor scroll's crops onto the target's papyrus statistics); [dress/doors.py](programs/dress/doors.py) (the two acceptance tests on dressed strokes); [dress/seat.py](programs/dress/seat.py) (development count of how well dressed pieces are told apart); [dress/curve.py](programs/dress/curve.py) (one grey curve a layer, read from bare papyrus)

---

<a id="moved-and-quilted-strokes-checked"></a>

## 5.9 Do moved and quilted strokes pass as ink?

*What readers see · 23 to 24 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether the net that won the First Letters prize answers moved or newly joined strokes like real ones, and stays quiet on their twins.

**What we did:** On 38 PHerc 0139 strokes we moved whole strokes, cut them along the best line, or quilted new strokes from 64 px patches. We measured the net's answer, the answer on the bare twin, and whether a detector tells a made stroke from a moved real one.

**What came out:** A moved stroke with 30 px or more of its own papyrus got 1.03 [1.01, 1.05] of its answer in place, and its twin -.001 [-.019, +.014] (aims .9 to 1.1 and under .02). Quilted strokes got .95 [.88, 1.01] but were told from moved real ones at .63 [.58, .68] (bar .60, .5 = cannot tell).

**Numbers:**

- answer to a moved stroke relative to in place: **1.03** [1.01, 1.05]
- quilted strokes told from moved real ones: **.63** [.58, .68]
- the same with patches matched in grain and depth: **.74** [.68, .79]

**Told with it:** Only the first two rows of the table were recounted. The detector result was later treated as information only, since being told apart does not show a stroke teaches nothing.

**Take away:** Move real strokes with a wide rim of their own papyrus, and call the new ground unknown rather than bare.

**Programs:** [ownink/quilt.py](programs/ownink/quilt.py) (joins new strokes from patches of real ones); [ownink/gap0211.py](programs/ownink/gap0211.py) (compares papyrus round strokes with the ground they move to)

---

<a id="made-ink-teaching-second-count"></a>

## 5.10 Does made ink teach the winner's net?

*Teaching test · 24 December 2026 · not shown · counted twice*

**We asked:** We wanted to know whether painted, dressed or calculated strokes added to 38 real ones help a rule learned on the First Letters winner's net.

**What we did:** A linear rule was fitted on the inner values of the winning net, on PHerc 0139, with 38 real strokes plus 200 other real or 200 made ones. The score on 29 other windows is how often an ink spot ranks above a bare one, over five draws of 38 strokes.

**What came out:** 38 real strokes read .884 (.5 = guessing). 200 more real strokes added +.010 [+.002, +.021]. 100 painted plus 100 dressed gave -.007 [-.018, +.004] and 100 calculated +.003 (99 % [-.011, +.019]): neither was shown to teach.

**Numbers:**

- gain from 200 more real strokes: **+.010** [+.002, +.021]
- gain from painted and dressed strokes: **-.007** [-.018, +.004]
- gain from calculated strokes, 99 %: **+.003** [-.011, +.019]
- first count: gain from real strokes, which showed the ruler was blind: **-.000** [-.007, +.003]

**Told with it:** Same windows as an earlier count whose ruler was blind, and two parts of the rule were chosen on them. The calculated arm was too small to decide, and its labels marked whole outlines although about .41 of those pixels carried no change.

**Take away:** First check that real ink added in the same place moves your judge; if it does not, a null for made ink means nothing.

**Later:** A third count with new windows and recipes, the same day, found some made strokes do teach such a rule.

**Programs:** [ownink/nt2.py](programs/ownink/nt2.py) (prepares crops for the second count); [ownink/ntcount2.py](programs/ownink/ntcount2.py) (counts the gain of each kind of added stroke)

---

<a id="made-ink-teaching-third-count"></a>

## 5.11 Thin film and smooth spots teach a rule

*Teaching test · 24 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether made strokes carrying the measured marks of real ink teach a rule on the winning net's inner values.

**What we did:** On PHerc 0139, 604 real strokes were split: rules were fitted on one half of the roll and judged on the other. To 38 real strokes we added 200 real ones, or 150 made ones (a thin film with a loosened surface, a mixture, smooth spots), or a seam of other bare papyrus with no ink.

**What came out:** All three made kinds added +.022 to +.033, against +.022 for 200 real strokes, up on 10 of 10 windings. A seam without ink added -.016 [-.044, +.013]. No rule, real or made, read reliably better than the untouched net (.877; .5 = guessing).

**Numbers:**

- gain from 200 real strokes, 99 %: **+.022** [.010, .034]
- gain from 150 film-and-loosening strokes, 99 %: **+.022** [.003, .042]
- gain from 150 smooth spots, 99 %: **+.033** [.011, .055]
- gain from a seam without ink, 99 %: **-.016** [-.044, +.013]

**Told with it:** A fitted rule, not a retrained net, and it never beat the net alone. One scroll, on which the recipes were also set. Smooth spots teach best although real ink has no such look.

**Take away:** Something that excites a reader as loudly as ink need not teach it, and what teaches need not look like ink.

**Programs:** [ownink/nt3.py](programs/ownink/nt3.py) (makes the crops and gets the net's inner values); [ownink/ntcount3.py](programs/ownink/ntcount3.py) (fits and judges a rule for each kind of added stroke); [ownink/ntfast.py](programs/ownink/ntfast.py) (faster solver for the same count)

---

<a id="big-lesson-with-made-ink"></a>

## 5.12 A large lesson with made ink on unseen rolls

*Teaching test · 27 December 2026 · worked in part · counted once*

**We asked:** We wanted to know whether the First Letters winner's net learns to tell made ink from the same laying without ink on rolls it had never seen.

**What we did:** A copy of the winning net trained for 1,120 updates. 40 % of each update was 7,168 windows of PHerc 0826, 0358 and 0813, each with one made stroke (real ink's columns or a thin film) and one ink-free twin, only the changed pixels labelled; 60 % was known data from other scrolls. 200 windows of the three rolls were kept aside.

**What came out:** It reads real ink no better: at two places where others have published writing or an ink map, the lines stood out by 1.02 before the lesson and by .96 after, -.05 [-.30, +.20]. It did learn the made ink: on windows kept aside the share of pairs where made ink scored above its twin rose from .605 to .765 (.5 = guessing), but only 51 of 100 windows rose. And it grew loud on untouched papyrus: its middle answer there went from .198 to .374.

**Numbers:**

- made ink above its twin on kept windows, end: **.7648**
- the same at the start: **.6054**
- middle answer on untouched papyrus, start: **.198**
- gain within windows: **+.084** [+.046, +.122]

**Told with it:** The error range of the gain is too narrow, because windows and not the seven squares they lie on were drawn again. The first network had learned many scrolls, none of the three used here.

**Take away:** If nothing in the lesson labels untouched papyrus, a net may learn to call much of it ink; use such a net by rank only, against bare papyrus it reads itself.

**Programs:** [copy/BIG/big.py](programs/copy/BIG/big.py) (places made strokes and twins and lays the training windows); [copy/BIG/count_kept.py](programs/copy/BIG/count_kept.py) (counts ink above twin on the kept windows)

---

<a id="painted-ink-tool-read-by-winner"></a>

## 5.13 The tool in mixed-ink/: does a good reader see laid ink?

*What readers see · 28 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know how the net that won the First Letters prize reads strokes made by our public tool painted-ink, next to real ones.

**What we did:** The tool fills any outline on bare papyrus with patches of real ink from public scrolls, joined along the cheapest cuts, and returns the inked stack, a twin without ink and the mask. The First Letters winner's reader scored 105 places of PHerc 0139 and 0009B. We also trained simple programs to tell laid strokes from real ones.

**What came out:** The reader scored .900 on the ink we laid and .892 on the same ink in its own place (1 is perfect, .5 guessing). Bare papyrus laid the same way scored .56. The real strokes whose outlines we used scored .824: the tool picks strong strokes to lay. Simple programs still told laid strokes from real ones, up to .77.

**Numbers:**

- the same ink in its own place: **.892**
- ink we laid, and the real strokes whose outlines we used, 105 places: **.900 and .824**
- bare papyrus laid the same way: **.56**
- simple programs, laid strokes against real ones: **.77, .69, .62**

**Told with it:** The reader had learned on both scrolls and on most of these strokes. At 19 of the 105 places it sees ink even without any. It is real ink cut anew, not new ink.

**Take away:** Compare laid ink with the same ink in its own place. A higher score than some other real stroke only says that strong ink was picked.

**Programs:** [laid_ink/work_painted-ink/v3/pkg/painted_ink/newshape.py](programs/laid_ink/work_painted-ink/v3/pkg/painted_ink/newshape.py) (fills an outline with patches of real ink); [laid_ink/work_painted-ink/v3/pkg/painted_ink/cuts.py](programs/laid_ink/work_painted-ink/v3/pkg/painted_ink/cuts.py) (joins patches along cheapest cuts); [laid_ink/work_painted-ink/v3/trial.py](programs/laid_ink/work_painted-ink/v3/trial.py) (lays the test windows); [laid_ink/work_painted-ink/v3/tell_v3.py](programs/laid_ink/work_painted-ink/v3/tell_v3.py) (tries to tell painted strokes from real ones)

---

<a id="painted-ink-first-teaching-look"></a>

## 5.14 First look: do rebuilt strokes teach a small reader?

*Teaching test · 28 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether a small reader learns as much from new strokes built out of the ink of 150 real ones as from those real strokes.

**What we did:** Small readers were taught on 150 real strokes, on new strokes built from their ink (with the tool's recipe before its last change), or on 665 other real crops, and scored on 464 real crops they had never met.

**What came out:** Real strokes gave .694 to .703 over three starts, new strokes built from them .693 (one start), 665 other real crops .703; the best plain grey value gave .547 (.5 = guessing). Built minus real was -.012 [-.027, +.004].

**Numbers:**

- taught on 150 real strokes, start 1: **.703**
- taught on new strokes built from those 150, one start: **.693**
- built minus real, 95 % by windows: **-.012** [-.027, +.004]
- best plain grey without a lesson: **.547**

**Told with it:** One start for the built strokes, small readers, and an older recipe than the released one. How close it comes to real ink as a teacher is left open.

**Take away:** Rebuilt real ink can teach a small reader, but one start cannot settle whether it teaches as well as the original.

**Programs:** [laid_ink/work_painted-ink/v3/pkg/painted_ink/newshape.py](programs/laid_ink/work_painted-ink/v3/pkg/painted_ink/newshape.py) (builds new strokes from real ink (later recipe))

---

<a id="many-more-real-letters"></a>

## 5.15 For comparison: 64 times more real letters

*Teaching test · 22 December 2026 · worked in part · counted twice*

**We asked:** We wanted a yardstick for made ink: how much does a small reader gain from about 64 times more real letters?

**What we did:** The same small reader was trained with 238 real letters, and again with about 15,000 extra Paris 4 letters and their bare papyrus, three starts each, and judged on 57 windows of PHerc 0814.

**What came out:** The score rose from .641 to .672 (.5 = guessing), a gain of +.032 [+.010, +.053]. A reader with about 2,200 letters from several scrolls still read better, .714.

**Numbers:**

- reader with 238 letters: **.641**
- with about 15,000 more Paris 4 letters: **.672**
- gain: **+.032** [+.010, +.053]

**Told with it:** Letters and bare papyrus changed together, the judge windows had been used before, and if each piece counts equally the gain is not shown. Part of this scroll was closed for a later test, and some of our tests touched it by mistake.

**Take away:** Which letters and bare papyrus you add may matter more than how many.

**Programs:** [realp4/real2.py](programs/realp4/real2.py) (trains the reader on the large letter list); [realp4/score_real64.py](programs/realp4/score_real64.py) (scores the maps)

---

<a id="straight-labels-and-bigger-reader"></a>

## 5.16 For comparison: straight labels and a bigger reader

*Teaching test · 22 December 2026 · worked in part · counted twice*

**We asked:** We wanted to know whether the same real letters teach more with labels moved onto the ink, or in a reader 200 times larger.

**What we did:** PHerc 0139 and 0814 training labels, which lay about 9 px off the ink, were moved back, and a half-million-weight reader was retrained. Separately a 107 million weight reader was trained on the same 2,216 real letters. Both were judged on 39 places of PHerc 0814.

**What came out:** Straight labels raised the score from .683 to .703 (+.020 [+.006, +.034]; .5 = guessing). The large reader scored .637 against .669 for the small one (-.032 [-.055, -.009]).

**Numbers:**

- crooked against straight labels on 0814: **.683 to .703** +.020 [+.006, +.034]
- large reader minus small reader on 0814: **-.032** [-.055, -.009]

**Told with it:** A second look on letters used before, three starts, one recipe. The judged windows hold blanked papyrus, where the large reader is sensitive, so size itself is not shown to be the cause.

**Take away:** Check that labels lie on the ink before making more ink or a bigger model.

**Programs:** [scale128/real1s.py](programs/scale128/real1s.py) (retrains with labels moved onto the ink); [scale128/big1.py](programs/scale128/big1.py) (trains the large reader on the same letters)

---

<a id="letter-reader-taught-on-made-up-letters"></a>

## 5.17 A letter finder taught on made-up lessons

*Teaching test · 22 December 2026 · did not work · counted once*

**We asked:** Can a small net taught only on made-up lessons tell where letters lie in an ink reader's output map?

**What we did:** The net reads one window of an ink reader's map in cells of 8 pixels. It was taught on the reader's maps of windows with their layers turned round, with made-up strokes and drawn pages added. It was then compared on used real windows with the best of several simple marks, such as the map smoothed.

**What came out:** On made-up maps it was ahead (.85 against .74), on real ones behind: .459 against .647 for the best simple mark, -.189 [-.294, -.051], where .50 is guessing. It also gave 2.17 % false letters against a limit of 2 %. A second version taught on real maps reached +.009 over the smoothed eye on held-back pieces where +.02 was asked, so it was not read.

**Numbers:**

- made-up lessons: letter finder against the best simple mark on real maps: **.459 against .647** -.189 [-.294, -.051]
- the same net on made-up maps: **.85 against .74**
- real marks lying below their surroundings in the reader's map: **28 %**
- second version, taught on real maps: gain on held-back pieces: **+0.0090 (.02 wanted)**

**Told with it:** Small test on windows already used; the explanation of why the lessons did not carry over is unchecked. It does not show that made-up lessons cannot work. Part of this scroll was closed for a later test, and some of our tests touched it by mistake. Several of its pieces show the same papyrus, so a place kept back there was not surely unseen.

**Take away:** Before teaching on made-up maps, measure how real marks look in a real reader's map: ours were smeared wider, often darker than their surroundings, and lay on a rougher ground than our lessons had.

**Programs:** [letters/lp/ground.py](programs/letters/lp/ground.py) (makes endless made-up maps of writing and of non-writing); [letters/lp/teach.py](programs/letters/lp/teach.py) (teaches the net on made-up maps); [letters/lp/judge.py](programs/letters/lp/judge.py) (one reading on used real windows against simple marks); [letters/lp/compare.py](programs/letters/lp/compare.py) (compares real marks with the made lessons); [letters/lp/teach2.py](programs/letters/lp/teach2.py) (second version, taught on real maps with labels)
