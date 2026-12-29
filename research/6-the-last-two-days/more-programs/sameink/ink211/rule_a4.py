p='LABS/sameink/the test page'; s=open(p).read(); i=s.index("## 3. The count")
s=s[:i]+"""## 3. The count, as the test rules fixes it (taken over whole; it stands over anything else on this page)
- **Time:** 8 hours of one core in all from 19:04, tuning included; two lessons at once count double; 2.5 hours stay kept for the look. When they are used up it ends, whatever stands.
- **One look, two judges in one pile:** PLACE_B (100 crops, 18 pieces; its third look) and PLACE_C of PLACE_E (the judge's pack line2judge, 23 pieces; its first; judges only, teaches nobody, nothing is tuned on it).
- **Three foods, five starts each (1 to 5), the mean of the starts:** own (PLACE_A's real strokes at home, plain), own varied (the same with the variation of reader211.py), made (ONE food, frozen before, with the same variation). Same reader (88 px, 12 a step), same steps, same number of windows a step. **The steps are chosen by what is best for OWN on PLACE_A.**
- **Two differences, pieces drawn again:** made less own, made less own varied. Words by the table of A4, section 3: MORE only if both ranges lie wholly above 0; 'variation teaches, not the made ink' if only made less own does; 'not clearly less' if made less own holds 0 with its lower end above -.03; CLEARLY LESS if wholly below 0; else NOT SHOWN.
- Beside it, no word: own and made together; each place apart; the score inside windows.
- Two recipes less than about .05 apart on PLACE_A are the same recipe: chosen by reason, not by the best number. Number of tuning rounds: at most FOUR, named now; all are told.

"""; open(p,'w').write(s); print('ok')
