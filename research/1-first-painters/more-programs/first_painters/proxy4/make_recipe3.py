"""
the judge the test rules: frozen by md5 before A3's first read; a later DR2b / DR3 test uses it unchanged. start3.py puts its md5 into A3_START.json, the go file pins that, every record carries it, read3a.py refuses any other."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate3 as G, a3data as A
TEXT = """# RECIPE A3: does synthetic ink, replacing half of the real batch at equal steps, improve a from-scratch reader?
Development screen on public TRAIN windows, never credit. Basis: PROPOSAL_A3.md 770d088d, the judge the test rulesa6365 and its A1 70f35f09. Frozen by md5 before A3's first read. After that read nothing here changes; a later DR2b / DR3 test uses this recipe as it is, with its own ground and family under its own test rules.

## Start
Only behind all of: the painter's checks A-D all PASS ({pv}, '{pl}'), the judge's test rules, the go file made by hand after our and the lead's review, O71's GO. Reader B's result plays no part.

## Data
- Ground {ground}: v5's folds (58cb8e63) without both inner sets, {nw} windows, excluded: {excl}. Split, seed and pinned inputs: SPLIT3.json. Units = surface components.
- Each fold is cut into two halves by component, 4 cells. The reader trains on one half and is tested on the other; the painter's model trained on the OTHER fold paints. Painter training, reader training and test share < 1 % of surface, dense, union, both directions (largest {ov}).

{cells}

- Letters, blank papyrus and chance come from the frozen scorer (unitscore.py 085227e1 through px.py): ink >= 128, blank >= 8 px from the field >= 64. Strips of 128 px next to neighbour windows count as not papyrus.

## Items and doses
- Dose d = 320 / 1,280 / 5,120 distinct painted crops per cell, nested, bins faint / mid / strong .45 / .35 / .20 at every dose. One crop = one letter outline of the training half on blank papyrus of another window of the training half, with its own noise seed (seed 20261217).
- Letters are taken in rounds: none is used k + 1 times before all were used k times.

{items}

- S = painted with ink. N = the same spot, halo and noise seed, painted without ink. Labels are the same for both: ink = outline >= 128, blank by the rule above, the window's own ink and everything else ignored.
- Painting: cg5's own functions, halo 20 px, 16 midpoint steps, guidance w as frozen in the checkpoint.
- Family {family} (file {fm}), painter {pv}; outlines: {out}

## Reader and training
- A2's network S (U-Net 24-48-72-96), 9,600 steps, seeds 1, 2, 3. AdamW, learning rate 1e-3 with 100 warm-up steps and cosine to 1 %, weight decay .01, label smoothing .05, crops of 128 px, quarter turns, flips, small gain / offset / depth tilt.
- Batch = 8 ink + 8 blank crops. R: 8 real. S_d / N_d: 4 real + 4 painted from the first d. R25: 8 real from the first 25 % of the windows of a2.order.
- The same seed gives every arm the same start weights, the same 8 blank crops (from ALL windows of the half, also in R25) and the same first 4 real ink crops.

## Steps of the work
1. R, R25, S and N at 5,120: 4 cells x 3 seeds = 48 runs. 2. Only if conditions 1 and 2 hold: S and N at 320 and 1,280, 48 runs (the 1,280 crops are painted again from the same seeds).

## Reading
- Score = per-letter AUC minus measured chance. ONE main test: the bins mixed .45 / .35 / .20. Single bins are printed, never decided on.
- One-sided 95 % bounds from 4,000 paired bootstrap draws: the same surface components and the same seeds in all arms and doses.
- Synthetic ink HELPS only if all three hold (no correction for multiplicity): (1) S - N at 5,120 > 0; (2) S - R at 5,120 > 0; (3) slope of S over log2(dose) > 0, each by its lower bound.
- 1 without 2: 'the null harms; no benefit shown'. 1 and 2 without 3: 'helps at this dose; growth not shown'.
- If 1 or 2 fails: with a lower bound of R - R25 > 0 the reader can gain from more ink and the synthetic ink did not deliver; otherwise the instrument is insensitive and the result says nothing about the ink. A fail means 'no gain of that size', not 'no gain'. The size that would be seen with 80 % power is printed.
- S - R is worded '{sr}'. It is not 'adding' ink.

## Tags on every record and reading
{tags}
- the four verdict lines of the painter's checks

## Known limits
- The dose repeats letters (table above).
- The painters were trained on whole folds, B2 windows included.
- {nres} windows share >= 1 % of their surface with a reserve SEGMENT (none lies on one, none touches a reserve window).
- S - R compares 4 real ink crops per batch with 8.

## Code (unitscore.py 085227e1, fetch5.py and CFG5.json 50cc445d come with it)
| file | md5 |
|---|---|
{code}

## Files of this ground and family
{files}
"""
def main(GD, ff, out):
    S = json.load(open(f'{GD}/SPLIT3.json')); O = json.load(open(f'{GD}/OVERLAP3.json')); F = G.family(ff); I = json.load(open(f"{GD}/{F['name']}/ITEMS3.json")); m = A.md5f; sp = m(f'{GD}/SPLIT3.json'); assert O['split_md5'] == I['split_md5'] == sp and I['family_md5'] == m(ff); H = os.path.dirname(os.path.abspath(__file__)); f3 = lambda d: ' / '.join(str(d[b]) for b in A.BINS)
    cells = '| cell | painter | training: windows, components, letters faint / mid / strong | test: windows, components, letters |\n|---|---|---|---|\n' + '\n'.join(f"| {c} | model {q['painter_fold']} | {len(q['train'])}, {q['comps_train']}, {f3(q['letters_train'])} | {len(q['test'])}, {q['comps_test']}, {f3(q['letters_test'])} |" for c, q in S['cells'].items())
    items = '| cell | usable letters faint / mid / strong | repeats per letter at 5,120 (mean; most) | blank papyrus: Mpx, share used, times repainted (mean; most) |\n|---|---|---|---|\n' + '\n'.join(f"| {c} | {' / '.join(str(t[b]['usable']) for b in A.BINS)} | {' / '.join(str(t[b]['reuse_mean']) for b in A.BINS)}; {' / '.join(str(t[b]['reuse_max']) for b in A.BINS)} | {t['blank']['blank_mpx']}, {t['blank']['touched_mpx'] / t['blank']['blank_mpx']:.0%}, {t['blank']['repaints_mean']}; {t['blank']['repaints_max']} |" for c, t in I['stats'].items())
    code = '\n'.join(f'| code/{f} | {m(f"{A.CODE}/{f}")} |' for f in [*A.PIN, 'cgen4/fetch5.py', *(f'proxy4/{q}.py' for q in ('a3data', 'gate3', 'fake3', 'split3', 'check_split3', 'items3', 'paint3', 'train3', 'read3a', 'pod3', 'kit3', 'start3'))]); files = '\n'.join(f'- {n} {h}' for n, h in [('SPLIT3.json', sp), ('OVERLAP3.json', m(f'{GD}/OVERLAP3.json')), (os.path.basename(ff), m(ff)), *((f'ITEMS3_{c}.npz', h) for c, h in I['files'].items())])
    t = TEXT.format(ground=S['ground'], nw=len(S['comp']), excl=f"{len(S['excluded'])} windows ({S['exclude']['what']}, list {S['exclude']['md5'][:8]})", ov=O['largest'], cells=cells, items=items, pv=F['painter']['version'], pl=F['painter']['verdict_first_line'], family=F['name'], fm=m(ff)[:8], out='a bank per cell' if F['outlines'] else "the teacher's own letter outlines", sr=G.SR, tags='\n'.join(f'- {x}' for x in [*G.TAGS, *F['tags']]), nres=len(S['reserve_segment_share']), code=code, files=files); open(out, 'w').write(t); G.recipe(out); print(out, m(out))
if __name__ == '__main__': main(*sys.argv[1:])
