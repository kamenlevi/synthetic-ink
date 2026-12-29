# Every kind of ink we made, in order

.5 is guessing and 1 is perfect, unless a line says otherwise. "Share" means the share of the answer that real ink gets. A dash means that nobody asked. Every line has its full record in [research/](../research).

## Calculated ink: the ink is new

| When (December 2026) | Kind | How it makes ink | Does a reader see it? | Does it teach? |
|---|---|---|---|---|
| 15 | Random and physics brushes | random effects inside the outline, or ink's mean depth profile with a thin coat and a tiny lift | – | – |
| 15 | Paint tuned for one reader | about 50 settings, searched until a strong reader says "ink" | the reader yes (.94 against bare papyrus), but plain texture numbers told it from real ink at .999 | – |
| 15 | Learned painter, versions 4 and 5 | a network fills the outline, given the papyrus round it | right texture, weak ink: .51 and .39 of real strength at a new spot | – |
| 15 | Delta painting | the network paints a place twice, with and without ink, and only the difference is added to the real papyrus | a detector tells it from untouched papyrus no better than with no ink (.540 and .575) | no gain seen yet: +.016 [-.016, +.043] |
| 18 | Measured profile | ink's measured rise in brightness, layer by layer | just under the bar | – |
| 18 | Following the bumps | the same ink, bent along the relief of the surface | no better than flat ink | – |
| 18 | A painter trained against critics | a network that had to pass for real | the third version still stood .48 [.32, .68] of the way from the goal to no paint at all | – |
| 18 to 19 | Six mixes beside real letters | flat ink, ink along the surface, measured profile, measured texture, measured edge | – | none is shown to change the lesson (from -.006 to +.003) |
| 19 | **Painter FE3** | measured depth, brightness, edge and ring; 34 of 35 statistics inside real ink's spread | our yardstick failed its own test | **a little: +.036 [+.016, +.055]** on faint marks of a new scroll; real letters there +.145. On clear letters a reader with 7,976 painted ones got .581, with 40 real faint ones .644, with none .544; the gap between paint and the 40 isn't shown |
| 19 to 22 | FE3 with one thing changed | brightness dial, more ink nearby, more varied outlines, deeper ink, ink in the fibre gaps, sunken papyrus | – | no change is shown to help; ink in the fibre gaps came out lower |
| 22 | **Letters with the look of clear ink** | whole new pages of letters, painted with a look measured on real clear ink of the same scroll | – | **our best painted lesson:** a strong reader taught with it read clear letters better than with our older paint, +.087 [+.058, +.117] on 379 letters (raw answer, 0 = no gain); the same pages with the old look +.007, not shown |
| 22 | Painter 9 | fine detail matched to clear ink, layer by layer | no: +.008, real letters +.468 (guessing 0); a strong public reader gave it 11 % of a real letter | – |
| 21 to 22 | Small learned painters | one stretches the papyrus's own pattern, one clears a stroke and refills it | at most about 3 %, and 5 %; the second one's papyrus without ink already drew 79 % | – |
| 22 | Paint for a larger lesson | painted on the very patches of 231 real letters, in their outlines | readers of real ink hardly: .523, three times as strong .519, the real letters .973 | a reader taught with paint saw it at .598 |
| 22 | PHerc 0139's look | the measured look of that scroll's ink | – | – |
| 24 to 27 | Film and plates | a thin film of matter, seen through a model of the scanner | the best kind, plates, drew .44 of the answer to real ink | simple readers learned from the film 108 % and 96 % of what real ink teaches, a small picture reader 62 %; on three other scrolls 82 %, 72 %, and 53 % and 42 % |
| 24 | Smooth spots, loosened film | a film that also evens the face or presses loose fibres down | louder than real ink: a smooth skin moved the reader by +2.42, real ink +1.89; but smoothness without any ink does so too | a rule taught with them learned as much as with real strokes, but none read better than the untouched reader |
| 25 | 29 physical forms | films, grains, drops, cracks, plates in many sizes | best: a film cut into plates by cracks, .61 of real ink's answer on fresh places | – |
| 25 to 26 | Plates with all marks of ink | plates that carry seven measured marks of real ink at once | .44 [.28, .61] of real ink's answer, the same plates without matter .04 | – |
| 26 to 27 | Plates from the coarse scan alone | needs no finer scan; six of seven marks inside real ink's width | – | – |
| 29 | Painter 11 | noise that gets all the statistics of real ink | .685; real ink .776, the same papyrus without ink .600 (on its tuning set) | – |
| 29 | **Painter 12, in [calculated-ink/](../calculated-ink)** | the papyrus's own pattern, changed the way ink changes it, plus ink's grey by depth | hardly: .56 to .61; real ink .84 | alone .595, 90 real strokes .665; half and half .649 |

One more painter was fitted to a roll we keep aside for a test. It was built and never tested, so it isn't here.

## Mixed ink: real ink, cut, joined or moved

| When (December 2026) | Kind | How it makes ink | Does a reader see it? | Does it teach? |
|---|---|---|---|---|
| 14 to 15 | Cut-out texture | the pattern of a real stroke, added to new papyrus or put in its place | our checks refused it five times; bare papyrus moved the same way looked like ink too | – |
| 14 | Added, or put in place | real ink added on top of new papyrus, or put in its place | put in place .18, .39, .73 of the ink found (faint, mid, strong), at home .20, .44, .75; added on top .11, .09, .30 | – |
| 17 | Real grain | fine grain of real strokes on top of paint | – | – |
| 18 | Ink as a difference from smooth papyrus | the letter less a smoothed papyrus, laid on new papyrus | failed before any run: the difference was papyrus, not ink | – |
| 22 | Quilt of blocks | outlines filled with 32 px blocks from about 16 letters | first read 92 % of real letters, the second gave no clear word; a later study found 94 % [83, 107] | – |
| 22 | Joined letters | 5 to 12 pieces of real strokes with soft seams, in new outlines | 91 % [81, 102] of a moved letter; the twin without ink 8 % [0, 16] | – |
| 22 | Moved letters with twins | whole real marks laid on other papyrus, each with a bare twin | – | a reader taught on them put moved ink above its twin in .622 of pairs [.559, .680], before .550 |
| 23 | Dressed strokes | strokes of one scroll given the look of another | no: a detector told them from real ones at .859 [.821, .893] | – |
| 23 to 24 | Moved, cut and quilted strokes | whole strokes with their rim, or new ones from 64 px patches | moved 1.03 [1.01, 1.05] of the answer at home, quilted .95 [.88, 1.01] | – |
| 27 | A big lesson with made ink | a copy of the good reader taught for 1,120 steps, two fifths of them made ink on three other scrolls | – | it learned the made ink (.605 to .765), but reads real writing no better (-.05 [-.30, +.20]) and calls more bare papyrus ink |
| 28 | **painted-ink, in [mixed-ink/](../mixed-ink)** | one to four pieces of real ink, joined along the cheapest cuts, on papyrus fitted to them | .900; the same ink at home .892 | the version before: .693 in one start, real strokes .694 to .703 |
| 28 | Sums of two inks | the patterns of two real strokes added | .823; the same ink at home .849 | – |
| 28 | New outlines for PHerc 0211, three recipes | several pieces of its own real ink in a new outline; in the last one bent as well | last recipe .947, the real strokes .925 | first try clearly less than the same ink at home, .57 and .67; then a little lower, .651 and .672, .630 and .678 |
| 29 | Moved whole, PHerc 0211 | one real piece, nothing cut or bent, on other papyrus | – | level: .719; at home .726, at home but turned, bent and resized .729 |

**Mixed ink is real ink.** A reader that sees it well has seen real ink. That is good for testing, but it doesn't show that ink can be made.
