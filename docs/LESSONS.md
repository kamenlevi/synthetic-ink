# What we learned about making ink

Every lesson names the test behind it; the numbers are in [RESULTS.md](RESULTS.md) and in [research/](../research).

## About ink in these scans

1. **Ink is faint and thin.** On 887 real strokes it is 2 to 5 greys of 255 brighter than the papyrus beside it, from the written face some 5 to 8 layers in. The fine pattern changes by 7 % at most.
2. **It doesn't look the same in every scroll.** On Paris 4 clear ink adds about 17 % fine detail; on PHerc 0139 none could be shown. Measure the scroll you paint for.
3. **Readers don't go by the averages.** Painter 9 matched the fine detail of clear ink layer by layer, and small readers scored it +.008 where real letters got +.468. Painter 12 got brightness and pattern nearly right, and the First Letters winner's reader gave .56 where real ink got .84.
4. **It takes a pattern of its own; pieces of 32 pixels are enough.** Blocks of that size from other letters kept 94 % of a moved letter's score. A fixed list of 30 patches of 8 pixels kept 5 %, 300 of them 77 %. That curve comes from the method; it does not count ink's patterns. Which part of the pattern matters is still open.

## About making it

5. **Add the change, don't rebuild the papyrus.** A network that cleared a stroke and drew it anew spoiled the papyrus: its twin without any ink already drew 79 % of the answer to a moved real letter. Adding only the difference left no trace that our detector could find.
6. **Make a bare twin with the same hand, every time.** Moved bare papyrus was told from untouched papyrus at .68 to .77. In another test a paste of bare papyrus in the shape of a letter drew 77 % of the answer to a pasted real letter.
7. **Hard seams look like ink.** With hard seams the twin without ink scored 54 % of a real letter, with soft ones 8 %.
8. **Adding two inks wears the pattern away a little:** .823 against .849 for the same ink at home.
9. **Take the look from clear ink of the same scroll.** Letters painted with it taught a strong reader better than our older paint (+.087 [+.058, +.117], raw answer, 0 = no gain). The same letters with the old look gained nothing we could show, and the look of another scroll gained nothing.
10. **Don't tune a paint until one reader likes it.** It learned to fool that reader (.94), and plain texture numbers told it from real ink at .999.
11. **Work out how much is a plain copy.** Our moved strokes once scored exactly like the originals (.862 and .862), and 82 % of what the reader saw there was a plain copy.
12. **Outlines run out faster than you think.** In one painter 49 % of the letters had a near copy; among real letters it was 5 to 6 %.

## About teaching with it

13. **Never centre the window on the letter.** Position alone read our painted windows at .84 and .80. The readers had learned the place.
14. **Real letters teach far more.** To a small reader that knew only other scrolls, paint on the new scroll's papyrus brought +.036 [+.016, +.055] on its faint marks; real letters of that scroll brought +.145.
15. **More paint soon stops helping.** From one to four times the paint the score rose a little; eight times brought no more, but there the share of real ink in the lessons had fallen as well.
16. **More places may help.** With real strokes from three places instead of one, a small reader rose on all three judges (.689 to .764, .664 to .710, .678 to .714). That is a first look and no more than a hint.
17. **Say what is bare, but carefully.** Calling all bare papyrus in a painted window "no ink" made a lesson worse (-.037 [-.060, -.013]). Leaving untouched papyrus without any label made a strong network call five times as much of it ink (.066 to .335 of the pixels), probably for that reason. Neither is solved.
18. **First show that your reader gains from more real ink.** Ours didn't: 887 real strokes taught them no more than 90. Such a reader can't show that made ink adds anything.
19. **Straight labels first.** The public labels of PHerc 0139 and 0814 lie 8 to 9 pixels down and right of the ink. The shift is 10 x (1 - f / c) pixels, with f the pixel size of the labels and c that of the scan. Moving them raised a small reader from .683 to .703.
20. **A label of 0 isn't bare papyrus.** On PHerc 0139 about a third of the places we had taken for bare had never been looked at by anybody.

## About testing it

21. **Ask bare papyrus first.** Our test of how varied the painted ink is was passed by the same papyrus without ink, so its result is void.
22. **Damaged papyrus passes for ink.** Bare papyrus shuffled in blocks of 8 pixels drew 90 % of a real letter's answer from small readers and 107 % from a strong one. A high score proves little; a low one is a safe no.
23. **A quick screen can mislead.** Ours put 18 of 28 pairs of paints in the wrong order; the full test had shown the right one.
24. **Hide known copies in every search for copies.** Ours found 20 of 20, so "no copy found" means something.

## What we would try next

- **Find out what a reader goes by.** Take real strokes apart and put one thing back at a time: how patchy the ink is inside a stroke, cracks and crust, patterns wider than a stroke. Painter 12 has none of these.
- **Judge with a reader that still gains from more real ink,** and show that first.
- **Paint into the fine scan.** Where a 2.4 µm scan exists, ink can be laid on the real fibres and then seen through the coarse scan. We have built this and shown it to one reader only (.44 of its answer to real ink).
- **Draw new kinds of ink more boldly.** Painter 12 pulls every kind of ink a good way towards the average, so its strokes are probably too much alike.
- **Use fresh judges.** The strokes of PHerc 0139 that judged painter 12 have been asked and are used up for us.
