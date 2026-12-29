p='LABS/sameink/the test page'; s=open(p).read()
a="## 4. Bounds"; assert s.count(a)==1
s=s.replace(a,"""**the judge's four changes (the test rules, a5670e9c) and the checker's three points of 16:35:51, taken in before any number:**
- (1) Nothing of the judging place goes into a lesson's made ink: no ink, no bare donor, no outline, no measured look. Everything is tuned on PLACE_A alone. **Main number: PLACE_A teaches, PLACE_B judges.** The other way round stands beside it as 'tuned on the judge'.
- (2) Yardstick: the teaching place's own real strokes at home as food. If their range doesn't reach above .5, the count is blind.
- (3) Point 3.2 first asks real against real (PLACE_A's real strokes against PLACE_B's). Then the programs learn on PLACE_A (real and made) and are counted on PLACE_B, whose made strokes hold PLACE_B's ink alone. All ranges: pieces drawn again, not crops.
- (4) Time: three foods (own real strokes, ONE made kind named before, other rolls' real strokes), both ways, one start, 500 steps, about 29 minutes. More only on our own yes with the hours named.
- Each made stroke is stored with its sources (piece, bare place, outline, turn); for MIXED the highest agreement with any one source is counted. Words: 'finds what the nets marked', never 'finds 0211's ink'; never 'the same as real ink'. MOVED is a yardstick, no made ink.
## 4. Bounds"""); open(p,'w').write(s)
q='LABS/sameink/the test page'; t=open(q).read(); t+="- **Cut short, 28 Dec, before any count (the judge, 16:35:09: our half hour of 24 December covers no 15 lessons):** only the lessons already running end (real 1, 2, 3, more 1, built 1). With one start of 'built' the word can only be 'a first look'. The rest waits for our own yes with the hours named.\n"; open(q,'w').write(t)
