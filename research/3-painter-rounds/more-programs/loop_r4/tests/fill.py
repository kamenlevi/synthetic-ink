"""fill.py: writes the measured table into ROUND4_DESIGN.md from the logs (numbers read, not typed)"""
import re, sys; H = 'LABS/loop_r4'; T = {s: open(f'{H}/logs/identity_r4_{s}.log').read() for s in 'AB'}
N = ('r4parent', 'r4real', 'r4sham', 'r4prof', 'r4soak'); t0 = {(s, n): re.search(rf'T0PRE {s} {n}: (\d+) crops, mean (\S+) grey, (\S+) standard errors .*?by layer (\[.*?\])', T[s]).groups() for s in 'AB' for n in N}
row = lambda n: f'| {n} | ' + ' | '.join(f'{t0[s, n][1]} grey, {t0[s, n][2]} SE' for s in 'AB') + ' |'
pk = {(s, n): [float(v) for v in t0[s, n][3].strip('[]').split(',')] for s in 'AB' for n in N}; I = {s: re.findall(r"install (\d+) s, (\S+) s a pair; RSS \S+ GB \{", T[s]) for s in 'AB'}
used = {s: re.search(rf"{s} DONORS_USED (\d+) letters .*?'letters': (\d+), 'size': (\d+), 'edge': (\d+), 'empty_ct': (\d+), 'ring': (\d+), 'no_bare_place': (\d+), 'kept': \d+, 'windows': (\d+).*? (\w{{32}})", T[s]).groups() for s in 'AB'}
gap = {s: re.search(r'mean gap (\S+), largest (\S+) grey', T[s]).groups() for s in 'AB'}; soak = {s: re.search(r'\(d\) r4soak: 60 letters.*?no px changed (\d+); every layer changes by < 1 grey level (\d+)', T[s]).groups() for s in 'AB'}; par = {s: re.search(r'\(d\) r4parent: 60 letters.*?no px changed (\d+); every layer changes by < 1 grey level (\d+)', T[s]).groups() for s in 'AB'}
low = [f'{n} on side {s} ({t0[s, n][2]})' for n in N for s in 'AB' if float(t0[s, n][2]) <= 3]
M = f'''T0's own brightness number: letter px minus bare px of the same crop, all 17 layers, 200 spent draws. The driver uses 1,200 draws, so its standard errors will be about 2.4 times smaller. The line is 3 SE.

| painter | side A | side B |
|---|---|---|
''' + '\n'.join(row(n) for n in N) + f'''

- **Under the line in this small sample:** {', '.join(low) if low else 'none'}. The bar stays where it is; the driver's own T0 decides. PAINT_PRESENT.md may stand in for r4sink, r4fibre and r4soak only (the judge 22:00:35).
- **On side A real ink sits 1 to 2 layers deeper than ours; on side B it does not.** Letter minus bare, layers 6 to 13. Side A: parent {pk['A', 'r4parent'][6:14]}, r4real {pk['A', 'r4real'][6:14]}. Side B: parent {pk['B', 'r4parent'][6:14]}, r4real {pk['B', 'r4real'][6:14]}. I did not align the layers, so this may be the papyrus and not the ink. A hint, not a finding.
- **Donors that pass every rule:** side A {used['A'][0]} of {used['A'][1]} in {used['A'][7]} windows; side B {used['B'][0]} of {used['B'][1]} in {used['B'][7]} windows. Most of the rest lie too near a window's edge ({used['A'][3]} and {used['B'][3]}) or have too little bare papyrus around them ({used['A'][5]} and {used['B'][5]}).
- **r4prof copies r4real's layer means inside each letter** to {gap['A'][0]} grey on average on side A and {gap['B'][0]} on side B; the largest miss is {gap['A'][1]} and {gap['B'][1]}. I expect the large ones where values are cut at 0 or 255, but I have not checked that.
- **Letters with no visible paint, of 60:** r4soak leaves {soak['A'][0]} and {soak['B'][0]} with no px changed (parent {par['A'][0]} and {par['B'][0]}), and {soak['A'][1]} and {soak['B'][1]} under 1 grey level in every layer (parent {par['A'][1]} and {par['B'][1]}). In r4prof and r4real this count means nothing, because ink and bare patch always differ; a donor whose ink is too weak to see still carries the label.
- **Time:** the ladder paints a pair in {min(float(x[1]) for s in 'AB' for x in I[s]):.2f} to {max(float(x[1]) for s in 'AB' for x in I[s]):.2f} s, and finding the bare places took {I['A'][0][0]} s on side A and {I['B'][0][0]} s on side B (up to 153 s when the Mac was busier).'''
C = '''- **Off = the parent:** with version 2's dials, 30 of 30 pairs a side equal version 2's own dv.py (62777a9f) in all 23 fields. Read in both logs.
- **One change only:** r4soak keeps the parent's spots, outlines and strengths in all 30 pairs a side.
- **The ladder's three** use the same spots, outlines and donors; the blank letter's px are equal in all three; nothing changes outside the two patches. All 30 pairs, both sides.
- **Donors:** own training half and even places only, checked in the painted pairs. the checker should check the lists.
- **In the test only,** the donor list is found once and reused for the three. The driver finds it anew each time.
- **Skeptic:** POST WITH CHANGES (skeptic/SKEPTIC_R4.md). Its points are in. It has not seen the code after the fixes.
- **Not tested:** any training, any reader, the driver's full 1,200 draws.
- Logs: logs/identity_r4_A.log, logs/identity_r4_B.log.'''
for s in 'AB': t = T[s]; assert f'{s} DONE' in t and '30 of 30 pairs, 23 fields: PASS' in t and 'r4soak: spot, outlines and raw strength as the parent in 30 of 30' in t and 'same in all three: ok' in t and 'even place only: ok' in t and 'both supports: ok' in t and 'sham-real 0, sham-prof 0' in t and 'CHECK' not in t, s
f = f'{H}/ROUND4_DESIGN.md'; d = open(f).read(); assert d.count('MEASURED_ALL') == d.count('CHECKS_ALL') == 1; d = d.replace('MEASURED_ALL', M).replace('CHECKS_ALL', C); open(f, 'w').write(d); print(M)
