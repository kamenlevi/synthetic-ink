# What we learned about making ink

Every lesson names the test behind it; the numbers are in [RESULTS.md](RESULTS.md) and in [research/](../research).

## About ink in these scans

1. **Ink is faint and thin.** On 887 real strokes it is 2 to 5 greys of 255 brighter than the papyrus beside it, from the written face some 5 to 8 layers in. The fine pattern changes by 7 % at most.
2. **It doesn't look the same in every scroll.** On Paris 4 clear ink adds about 17 % fine detail; on PHerc 0139 none could be shown. Measure the scroll you paint for.
3. **Readers don't go by the averages.** Painter 9 matched the fine detail of clear ink layer by layer, and small readers scored it +.008 where real letters got +.468. Painter 12 got brightness and pattern nearly right, and the First Letters winner's reader gave .56 where real ink got .84.
4. **It takes a pattern of its own; pieces of 32 pixels are enough.** Blocks of that size from other letters kept 94 % of a moved letter's score. A fixed list of 30 patches of 8 pixels kept 5 %, 300 of them 77 %. That curve comes from the method; it does not count ink's patterns. Which part of the pattern matters is still open.
5. **Ink sits in the top skin.** In the finer scans of PHerc 0139 it is a thin brightening in the outermost few µm of the written face, in spots of uneven strength. The strong reader goes by the top 25 µm: with the top of the pattern alone .72 of its work was left, with the body alone nothing.
6. **Smooth papyrus passes for ink.** A wholly even patch of bare papyrus drew .77 of what the skin of real ink draws on the 13 strokes we can show, .85 on all 18. Only as even as real ink leaves it, it drew nothing.

## About making it

7. **Add the change, don't rebuild the papyrus.** A network that cleared a stroke and drew it anew spoiled the papyrus: its twin without any ink already drew 79 % of the answer to a moved real letter. Adding only the difference left no trace that our detector could find.
8. **Make a bare twin with the same hand, every time.** Moved bare papyrus was told from untouched papyrus at .68 to .77. In another test a paste of bare papyrus in the shape of a letter drew 77 % of the answer to a pasted real letter.
9. **Hard seams look like ink.** With hard seams the twin without ink scored 54 % of a real letter, with soft ones 8 %.
10. **Adding two inks wears the pattern away a little:** .823 against .849 for the same ink at home.
11. **Take the look from clear ink of the same scroll.** Letters painted with it taught a strong reader better than our older paint (+.087 [+.058, +.117], raw answer, 0 = no gain). The same letters with the old look gained nothing we could show, and the look of another scroll gained nothing.
12. **Don't tune a paint until one reader likes it.** It learned to fool that reader (.94), and plain texture numbers told it from real ink at .999.
13. **Work out how much is a plain copy.** Our moved strokes once scored exactly like the originals (.862 and .862), and 82 % of what the reader saw there was a plain copy.
14. **Outlines run out faster than you think.** In one painter 49 % of the letters had a near copy; among real letters it was 5 to 6 %.
15. **Cracked plates came nearest among the calculated kinds.** Of 29 physical forms of ink, a 10 µm film cut into plates by cracks drew the most from the First Letters winner's reader, .61 of real ink's answer on fresh places. It lost one of real ink's other marks, so the search isn't over. That was on six windows. In a later test on twenty, such plates drew .44, and torn out, with no ink at all, .25.
16. **Stronger paint isn't the answer.** Argus V3 gave painter 9 11 % of a real letter, three times as strong 37 %, ten times as strong 68 %. Small readers saw no more of it at any strength. It gave 66 % as well when the same paint was taken away, thirty times as strong. So a large dose only disturbs it.
17. **Real ink runs out.** The ink of 547 real letters is enough for about 1,100 to 1,400 made ones. Outlines have no end, ink has.

## About teaching with it

18. **Never centre the window on the letter.** Position alone read our painted windows at .84 and .80. The readers had learned the place.
19. **Real letters teach far more.** To a small reader that knew only other scrolls, paint on the new scroll's papyrus brought +.036 [+.016, +.055] on its faint marks; real letters of that scroll brought +.145.
20. **More paint soon stops helping.** From one to four times the paint the score rose a little; eight times brought no more, but there the share of real ink in the lessons had fallen as well.
21. **More places may help.** With real strokes from three places instead of one, a small reader rose on all three judges (.689 to .764, .664 to .710, .678 to .714). That is a first look and no more than a hint.
22. **Say what is bare, but carefully.** Calling all bare papyrus in a painted window "no ink" made a lesson worse (-.037 [-.060, -.013]). Leaving untouched papyrus without any label made a strong network call five times as much of it ink (.066 to .335 of the pixels), probably for that reason. Neither is solved.
23. **First show that your reader gains from more real ink.** Ours didn't: 887 real strokes taught them no more than 90. Such a reader can't show that made ink adds anything.
24. **Straight labels first.** The public labels of PHerc 0139 and 0814 lie 8 to 9 pixels down and right of the ink. The shift is 10 x (1 - f / c) pixels, with f the pixel size of the labels and c that of the scan. Moving them raised a small reader from .683 to .703.
25. **A label of 0 isn't bare papyrus.** On PHerc 0139 about a third of the places we had taken for bare had never been looked at by anybody.
26. **What paint is worth, on clear letters.** A small reader without any letter of Paris 4 scored .544, with 7,976 painted ones .581, with 40 real faint ones .644, with all the real ink .973. The step from the painted to the 40 real ones isn't shown.
27. **Whether made ink helps where real ink is scarce is open.** One first look says yes: beside 1,440 cells of real ink, calculated ink added +.057 [+.044, +.068] to a simple reader, beside 5,414 about +.025, beside all 38,618 nothing. But nobody asked what the same papyrus without ink adds, and the test planned for it was never run. One planned test says yes as well: beside 38 real strokes, 150 made ones taught a rule as much as 200 more real ones (+.022 to +.033 against +.022), but that rule never beat the strong reader alone. Five other planned tests, beside a quarter of the real ink (twice), 40 real letters, 90 and 38 real strokes, showed no gain.
28. **On a scroll without marked letters, calculated ink taught about as much as the real ink of other scrolls, or more. But it isn't shown that the ink does it.** Measured against as many real ink cells of the scroll itself, drawn from all its windows, a small network reached .84, .89 and .74 with calculated ink and .80, .80 and .70 with other scrolls' real ink (PHerc 0841, 0009B, 0139). That was a first look, and the recipe was chosen with such results in view. In the one test planned beforehand, on Paris 4, both fell far short, .42 and .27, where .90 was asked. And there papyrus without any ink, only with its own pattern made stronger, taught a simple rule more than the calculated ink did (.76 against .53). Some 19 of 100 of that test's cells lay in a set we had closed, by mistake.
29. **Swap two letters on the same spot.** Then a reader can't profit from remembering the place: that gain fell from +.191 to -.022.
30. **The place alone teaches too.** Strokes' places without any ink taught a small picture network .84 of what real ink teaches it.

## About testing it

31. **Ask bare papyrus first.** Our test of how varied the painted ink is was passed by the same papyrus without ink, so its result is void.
32. **Damaged papyrus passes for ink.** Bare papyrus shuffled in blocks of 8 pixels drew 90 % of a real letter's answer from small readers and 107 % from a strong one. A high score proves little; a low one is a safe no.
33. **A quick screen can mislead.** Ours put 18 of 28 pairs of paints in the wrong order; the full test had shown the right one.
34. **Know what your judge has learned.** We thought the First Letters winner's reader had learned 12 windings of PHerc 0139; it was 28.
35. **Hide known copies in every search for copies.** Ours found 20 of 20, so "no copy found" means something.

## What we would try next

More ideas, each with a way to test it, are in [IDEAS.md](IDEAS.md).

- **Give each papyrus the ink of its own scroll.** It gave our best painted lesson, and mixing scrolls blurs what each ink does: the ink of PHerc 0139 calms the fine pattern at the written face, that of PHerc 0009B stirs it.
- **Find out what a reader goes by.** Take real strokes apart and put one thing back at a time: how patchy the ink is inside a stroke, cracks and crust, patterns wider than a stroke. Painter 12 has none of these.
- **Judge with a reader that still gains from more real ink,** and show that first.
- **Paint into the fine scan.** Where a 2.4 µm scan exists, ink can be laid on the real fibres and then seen through the coarse scan. We have built this and shown it to one reader only (.44 of its answer to real ink).
- **Draw new kinds of ink more boldly.** Painter 12 pulls every kind of ink a good way towards the average, so its strokes are probably too much alike.
- **Use fresh judges.** The strokes of PHerc 0139 that judged painter 12 have been asked and are used up for us.
