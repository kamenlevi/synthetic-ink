"""T0 part 1: self-test of letter_rule.py on synthetic maps (no data opened). Every check must PASS.
v1: split null (half A sets t and the unit bar, half B gives the out-of-sample null rate); a realistic null size.
Run: python -I -B selftest_rule.py OUT.json"""
import json
import sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import letter_rule as R  # noqa: E402

H, W = 900, 3000
h_px, w_px = 40, 6
SIG, AMIN = 2.5, 20
NBLIND = int(sys.argv[2]) if len(sys.argv) > 2 else 40
checks = {}


def letter_line(img, z0, u_start, n):
    u = u_start
    for _ in range(n):
        img[z0:z0 + h_px, u:u + w_px] = True
        img[z0:z0 + h_px, u + 22:u + 22 + w_px] = True
        img[z0:z0 + w_px, u:u + 28] = True
        u += int(1.6 * h_px)
    return img


# layout: margins (null) left and right, text block in the middle (read)
valid = np.ones((H, W), bool)
null_geom = np.zeros((H, W), bool)
null_geom[:, :800] = True
null_geom[:, 2200:] = True
truth = np.zeros((H, W), bool)
for z0 in (150, 260, 370):
    letter_line(truth, z0, 1000, 8)
protected = np.zeros((H, W), bool)
protected[500:620, 900:1600] = True
truth_prot = letter_line(np.zeros((H, W), bool), 530, 950, 8)
train_dist = np.full((H, W), np.inf)
train_dist[640:760, 1700:2100] = 0.0
truth_train = letter_line(np.zeros((H, W), bool), 670, 1720, 5)
cue = np.zeros((H, W), bool)
for (z, u) in [(60, 1100), (60, 1500), (480, 1800), (800, 1200), (800, 1500), (90, 1900)]:
    cue[z:z + 30, u:u + 30] = True

elig = R.eligible(valid, protected, train_dist, edge_px=32, gap_vox=16)
checks['edge_margin'] = bool(not elig[:32].any() and not elig[:, -32:].any())
checks['protected_excluded'] = bool(not (elig & protected).any())
checks['train_overlap_excluded'] = bool(not (elig & (train_dist < 16)).any())
null_mask = null_geom & elig
read_mask = elig & ~null_geom

# places of similar size (v3 of this test): null = each margin column cut 4 x 4 (32 places, split A / B by id);
# read = the text block cut 10 x 4 (40 places). v2's 10 read strips held all planted ink in 3-4 places, too few
# for a place-level test (logged); real folds hold 40 kit places (0211) or ~15 segments a cell (0814).
bands = np.array_split(np.arange(H), 4)
null_place = np.full((H, W), -1)
pid = 0
for c0, c1 in ((0, 800), (2200, W)):
    for cs in np.array_split(np.arange(c0, c1), 4):
        for b in bands:
            null_place[b[0]:b[-1] + 1, cs[0]:cs[-1] + 1] = pid
            pid += 1
null_place[~null_mask] = -1
A_ids, B_ids = R.split_null(range(pid))
nullA = np.isin(null_place, list(A_ids))
nullB = np.isin(null_place, list(B_ids))
read_blocks = [(st, b) for st in np.array_split(np.arange(800, 2200), 10) for b in bands]   # 40 read places


text_block = np.zeros((H, W), bool)
text_block[:, 800:2200] = True


def reader(seed, ink_gain, shared_cue=None, cue_gain=0.0, text_offset=0.0):
    g = np.random.default_rng(seed)
    p = ndi.gaussian_filter(g.normal(0.0, 1.0, (H, W)), SIG) * 3.0 * SIG
    p += ink_gain * (truth | truth_prot | truth_train)
    p += text_offset * text_block          # a planted 'text papyrus differs from margins' effect (fix 3)
    if shared_cue is not None:
        p += cue_gain * shared_cue
    return 1.0 / (1.0 + np.exp(-(p - 2.0)))


def run_rule(p):
    """the rule on one map: t and bar from null A; FOUND in read and null B; EXCESS by places"""
    t = R.threshold(p, nullA)
    if t is None:
        return None
    _, _, sA = R.units(p, t, nullA, AMIN)
    bar = R.unit_bar(sA)
    if bar is None:
        return {'word': 'NO NULL', 'null_A_units': int(len(sA))}
    lab, _, s = R.units(p, t, read_mask, AMIN)
    f = R.found(s, bar)
    labB, _, sB = R.units(p, t, nullB, AMIN)
    fB = R.found(sB, bar)
    fp, ap, nfp, nap = [], [], [], []
    for st, bz in read_blocks:
        sm = np.zeros((H, W), bool)
        sm[bz[0]:bz[-1] + 1, st[0]:st[-1] + 1] = True
        ids = np.unique(lab[sm & (lab > 0)])
        fp.append(int(f[ids - 1].sum()) if ids.size else 0)
        ap.append((read_mask & sm).sum() / 1e4)
    for k in sorted(B_ids):
        sm = null_place == k
        ids = np.unique(labB[sm & (labB > 0)])
        nfp.append(int(fB[ids - 1].sum()) if ids.size else 0)
        nap.append(sm.sum() / 1e4)
    ex = R.excess(fp, ap, nfp, nap)
    return {'t': t, 'bar': bar, 'lab': lab, 'found': f, 'excess': ex, 'word': ex['word'] if ex else 'NONE', 'nfp': nfp, 'nap': nap,
            'null_A_units': int(len(sA)), 'found_n': int(f.sum()), 'null_B_found': int(fB.sum())}


finder = reader(1, ink_gain=4.0, shared_cue=cue, cue_gain=4.0)
conf_shared = reader(2, ink_gain=4.0, shared_cue=cue, cue_gain=4.0)
conf_indep = reader(3, ink_gain=4.0)
rf = run_rule(finder)
checks['null_exists'] = rf is not None and rf['word'] != 'NO NULL'
lab, f = rf['lab'], rf['found']
n = len(f)
idx = np.arange(1, n + 1)
mx = lambda m: (ndi.maximum(m.astype(np.uint8), lab, idx) > 0) if n else np.zeros(0, bool)
checks['found_some'] = bool(f.sum() > 0)
checks['ink_reader_reads_excess'] = rf['word'] == 'EXCESS'
checks['no_unit_on_protected'] = bool(not mx(protected).any())
checks['no_unit_on_training'] = bool(not mx(train_dist < 16).any())
touch = mx(ndi.binary_dilation(truth, structure=R.EIGHT, iterations=8))
on_cue = mx(ndi.binary_dilation(cue, iterations=4))
prec_found = float(touch[f].mean()) if f.any() else float('nan')


def conf_mask(p):
    r = run_rule(p)
    return np.isin(r['lab'], np.nonzero(r['found'])[0] + 1)


cc_s = R.confirmed(lab, f, conf_mask(conf_shared), r_px=4)
cc_i = R.confirmed(lab, f, conf_mask(conf_indep), r_px=4)
prec_s = float(touch[cc_s].mean()) if cc_s.any() else float('nan')
prec_i = float(touch[cc_i].mean()) if cc_i.any() else float('nan')
checks['shared_cue_survives_confirmation_and_lowers_precision'] = bool((cc_s & on_cue).any() and prec_s < 1.0)
checks['independent_confirmer_removes_cue'] = bool(not (cc_i & on_cue).any() and prec_i >= prec_s)
L = R.letters(np.isin(lab, np.nonzero(cc_i)[0] + 1), h_px=h_px, w_px=w_px)
n_letter = sum(d['letter_sized_on_line'] for d in L)
checks['letters_found_on_lines'] = bool(n_letter >= 12)

# fix 6: the line condition is each group's OWN line, no chaining. A staircase g1 / g2 / g3, each 18 px (< h/2 = 20)
# above the next: g2 has two others within h/2 of its own centroid; g1 and g3 have one each (36 px apart).
st = np.zeros((300, 400), bool)
for k, (z0, u0) in enumerate([(100, 50), (118, 120), (136, 190)]):
    st[z0:z0 + h_px, u0:u0 + w_px] = True
    st[z0:z0 + h_px, u0 + 22:u0 + 22 + w_px] = True
    st[z0:z0 + w_px, u0:u0 + 28] = True
Ls = sorted(R.letters(st, h_px=h_px, w_px=w_px), key=lambda d: d['u0'])
checks['fix6_staircase_only_middle_on_line'] = [d['letter_sized_on_line'] for d in Ls] == [False, True, False]

# fix 2: chance confirmation. An independent clean confirmer passes; a dense confirmer (big random blobs over ~15 %
# of the read area, no relation to the ink) confirms by chance and must not let labels in.
cmask_i = conf_mask(conf_indep)
ch_i = R.chance_confirmation(lab, f, cmask_i, read_mask, h_px=h_px)
g = np.random.default_rng(77)
dense = np.zeros((H, W), bool)
for _ in range(260):
    z, uu = g.integers(0, H - 60), g.integers(800, 2140)
    dense[z:z + 60, uu:uu + 60] = True
dense &= read_mask
ch_d = R.chance_confirmation(lab, f, dense, read_mask, h_px=h_px)
checks['fix2_independent_confirmer_allowed'] = ch_i['labels_allowed']
checks['fix2_dense_chance_confirmer_refused'] = (not ch_d['labels_allowed']) and ch_d['real'] > 0
# 17:23 (shifts decide too): a confirmer whose FOUND units sit 2 h along the sheet from the finder's own (same lines,
# wrong place) confirms many by line structure; one shift realigns it, so it must be refused.
off = np.roll(conf_mask(conf_indep), int(2 * h_px), axis=1) & read_mask
ch_o = R.chance_confirmation(lab, f, off, read_mask, h_px=h_px)
checks['fix2b_confirmer_offset_along_line_refused'] = (not ch_o['labels_allowed']) and ch_o['real'] > 0 and \
    ch_o['shifted_max'] >= ch_o['real']

# 17:23: the text-vs-margin test (C4): FOUND units at least 2m from every label, per cm2 of read papyrus at least 2m
# from every label, against null half B. An ink-only reader shows no difference; a no-ink reader with a planted
# text-vs-margin offset is flagged.
MPX = 8
labels_all = truth | truth_prot | truth_train
far_px = ndi.distance_transform_edt(~labels_all) >= 2 * MPX


def tm(p):
    r = run_rule(p)
    if r is None or 'lab' not in r:
        return None
    lab_, f_ = r['lab'], r['found']
    far_u = R.far_from_labels(lab_, len(f_), labels_all, 2 * MPX) & f_
    fp, ap = [], []
    for st_, bz in read_blocks:
        sm = np.zeros((H, W), bool)
        sm[bz[0]:bz[-1] + 1, st_[0]:st_[-1] + 1] = True
        ids = np.unique(lab_[sm & (lab_ > 0)])
        fp.append(int(far_u[ids - 1].sum()) if ids.size else 0)
        ap.append((read_mask & sm & far_px).sum() / 1e4)
    return R.text_vs_margin(fp, ap, r['nfp'], r['nap'])


tm_ink = [tm(reader(700 + k, ink_gain=4.0)) for k in range(10)]
tm_off = [tm(reader(800 + k, ink_gain=4.0, text_offset=0.5)) for k in range(10)]
tm_finder = tm(finder)
checks['tm_ink_only_reader_no_difference_9of10'] = sum(x['word_text_vs_margin'] == 'NO DIFFERENCE SHOWN' for x in tm_ink) >= 9
checks['tm_text_offset_reader_flagged_9of10'] = sum(x['word_text_vs_margin'] == 'TEXT PAPYRUS ABOVE THE NULL' for x in tm_off) >= 9

# fix 3: the scrambled-label control. A reader with no ink knowledge but a planted text-vs-margin offset reads EXCESS
# (so the control flags the fold); without the offset it is the blind reader calibrated below.
scr_words = [run_rule(reader(500 + k, ink_gain=0.0, text_offset=0.5))['word'] for k in range(10)]
checks['fix3_scrambled_reader_with_text_offset_flagged_9of10'] = sum(w == 'EXCESS' for w in scr_words) >= 9

words, nA = [], []
for s in range(NBLIND):
    r = run_rule(reader(100 + s, ink_gain=0.0))
    words.append(r['word'] if r else 'NONE')
    nA.append(r['null_A_units'] if r else 0)
n_false = sum(w == 'EXCESS' for w in words)
n_nonull = sum(w == 'NO NULL' for w in words)
checks['blind_null_usable_95pc'] = n_nonull <= 0.05 * NBLIND
checks['blind_false_excess_at_most_5pc'] = n_false <= 0.05 * NBLIND   # nominal 2.5 %; v1 (bootstrap) gave 17 of 200

res = {'checks': checks, 'all_pass': all(checks.values()), 'threshold': rf['t'], 'unit_bar': rf['bar'],
       'chance_independent': {k: v for k, v in ch_i.items() if k not in ('relocated', 'shifted')},
       'chance_dense': {k: v for k, v in ch_d.items() if k not in ('relocated', 'shifted')},
       'chance_offset_2h': {k: v for k, v in ch_o.items() if k not in ('relocated', 'shifted')},
       'text_vs_margin': {'ink_only': [(x['word_text_vs_margin'], round(x['p_perm'], 4)) for x in tm_ink],
                          'text_offset': [(x['word_text_vs_margin'], round(x['p_perm'], 4)) for x in tm_off],
                          'finder_with_shared_cue_print_only': (tm_finder['word_text_vs_margin'], tm_finder['p_perm'])},
       'scrambled_offset_words': scr_words,
       'null_A_units': rf['null_A_units'], 'found_units': rf['found_n'], 'null_B_found': rf['null_B_found'],
       'excess': rf['excess'], 'precision_found': prec_found, 'precision_confirmed_shared_cue': prec_s,
       'precision_confirmed_independent': prec_i, 'letters': int(n_letter),
       'blind': {'false_excess': f'{n_false} of {NBLIND}', 'no_null': f'{n_nonull} of {NBLIND}',
                 'null_A_units_median': float(np.median(nA)), 'words': words}}
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'blind'} | {'blind': {k: v for k, v in res['blind'].items() if k != 'words'}}, indent=1))
sys.exit(0 if res['all_pass'] else 1)
