"""STATCHOICE.md: compare A8's candidate permutation statistics on synthetic maps only (selftest_rule.py's layout,
readers and rule); apply the filed choice rule. Run: python -I -B statchoice.py OUT.json"""
import json
import sys
import numpy as np
from scipy import stats
HERE = __file__.rsplit('/', 1)[0]
sys.path.insert(0, HERE)
import letter_rule as R  # noqa: E402

src = open(f'{HERE}/selftest_rule.py').read()
pre = src[:src.index('bands = np.array_split')]
rd = src[src.index('text_block = np.zeros'):src.index('def run_rule(')]
G = {'__file__': f'{HERE}/selftest_rule.py', '__name__': 'statchoice'}
sys.argv = [sys.argv[0], sys.argv[1], '1']
exec(compile(pre + rd, 'selftest_rule.py', 'exec'), G)
H, W, AMIN = G['H'], G['W'], G['AMIN']
read_mask, null_mask, reader = G['read_mask'], G['null_mask'], G['reader']
labels_all = G['truth'] | G['truth_prot'] | G['truth_train']
bands = np.array_split(np.arange(H), 4)
PERMS, SEED = 4000, 9101
STATS = ('S1_ratio', 'S2_meanrate', 'S3_excesscount', 'S4_pooledz')


def tiling(cols, width, mask):
    img = np.full((H, W), -1)
    pid = 0
    for c0, c1 in cols:
        for cs in np.array_split(np.arange(c0, c1), (c1 - c0) // width):
            for b in bands:
                img[b[0]:b[-1] + 1, cs[0]:cs[-1] + 1] = pid
                pid += 1
    img[~mask] = -1
    return img, pid


RT = {w: tiling([(800, 2200)], w, read_mask) for w in (100, 200)}
NT = {w: tiling([(0, 800), (2200, W)], w, null_mask) for w in (100, 200)}
CONDS = {'EQUAL': (200, 200), 'READ_SMALLER_1to2': (100, 200), 'READ_LARGER_2to1': (200, 100)}


def assign(lab, n, place_img):
    """the place holding most of each unit's pixels (-1 if none)"""
    if n == 0:
        return np.zeros(0, int)
    m = (lab > 0) & (place_img >= 0)
    u, pl = lab[m] - 1, place_img[m]
    out = np.full(n, -1)
    if u.size:
        key = u.astype(np.int64) * 100000 + pl
        k, cnt = np.unique(key, return_counts=True)
        uu, pp = k // 100000, k % 100000
        order = np.lexsort((-cnt, uu))
        first = np.ones(order.size, bool)
        first[1:] = uu[order][1:] != uu[order][:-1]
        out[uu[order][first]] = pp[order][first]
    return out


def counts(units_place, sel, n_places):
    return np.bincount(units_place[(units_place >= 0) & sel], minlength=n_places)[:n_places]


def area(place_img, n_places):
    return np.bincount(place_img[place_img >= 0], minlength=n_places)[:n_places] / 1e4


def perm_p(f, a, nf, na, stat):
    f, a, nf, na = (np.asarray(x, float) for x in (f, a, nf, na))
    k1, k2 = a > 0, na > 0
    f, a, nf, na = f[k1], a[k1], nf[k2], na[k2]
    F, A = np.concatenate([f, nf]), np.concatenate([a, na])
    n1 = f.size
    lam = F.sum() / A.sum()
    if stat == 'S1_ratio':
        S = lambda g1, g2: F[g1].sum(-1) / A[g1].sum(-1) - F[g2].sum(-1) / A[g2].sum(-1)
    elif stat == 'S2_meanrate':
        r = F / A
        S = lambda g1, g2: r[g1].mean(-1) - r[g2].mean(-1)
    elif stat == 'S3_excesscount':
        d = F - lam * A
        S = lambda g1, g2: d[g1].mean(-1) - d[g2].mean(-1)
    else:
        z = (F - lam * A) / np.sqrt(lam * A) if lam > 0 else np.zeros_like(F)
        S = lambda g1, g2: z[g1].mean(-1) - z[g2].mean(-1)
    obs = S(np.arange(n1), np.arange(n1, F.size))
    order = np.argsort(np.random.default_rng(SEED).random((PERMS, F.size)), axis=1)
    st = S(order[:, :n1], order[:, n1:])
    return float((1 + np.sum(st >= obs - 1e-12)) / (1 + PERMS))


AREAS = {('R', w): area(RT[w][0], RT[w][1]) for w in RT}
for w in NT:
    A_ids, B_ids = R.split_null(range(NT[w][1]))
    NT[w] = NT[w] + (sorted(A_ids), sorted(B_ids))


def one_map(p, far_only=False):
    """per null tiling: the rule (t, bar from null A), then per condition and density the four p values"""
    res = {}
    rule = {}
    for nw in NT:
        img, n, A_ids, B_ids = NT[nw]
        nullA, nullB = np.isin(img, A_ids), np.isin(img, B_ids)
        t = R.threshold(p, nullA)
        if t is None:
            return None
        _, _, sA = R.units(p, t, nullA, AMIN)
        bar = R.unit_bar(sA)
        if bar is None:
            return None
        lab, _, s = R.units(p, t, read_mask, AMIN)
        f = R.found(s, bar)
        labB, _, sB = R.units(p, t, nullB, AMIN)
        fB = R.found(sB, bar)
        if far_only:
            f = f & R.far_from_labels(lab, len(f), labels_all, 16)
        rule[nw] = (lab, f, labB, fB, img, B_ids)
    for cname, (rw, nw) in CONDS.items():
        lab, f, labB, fB, img, B_ids = rule[nw]
        rimg, rn = RT[rw]
        ur = assign(lab, len(f), rimg)
        ub = assign(labB, len(fB), np.where(np.isin(img, B_ids), img, -1))
        bidx = np.array(B_ids)
        nb_area = area(np.where(np.isin(img, B_ids), img, -1), NT[nw][1])[bidx]
        for dens in (('SPARSE', 'DENSE') if not far_only else ('SPARSE',)):
            sel_r = f if dens == 'SPARSE' else np.ones(len(f), bool)
            sel_b = fB if dens == 'SPARSE' else np.ones(len(fB), bool)
            cr = counts(ur, sel_r, rn)
            cb = counts(ub, sel_b, NT[nw][1])[bidx]
            ar = AREAS[('R', rw)]
            if far_only:
                ar = area(np.where(np.asarray(R.ndi.distance_transform_edt(~labels_all) >= 16), rimg, -1), rn)
            res[(cname, dens)] = {s_: perm_p(cr, ar, cb, nb_area, s_) for s_ in STATS}
    return res


def tally(maps, alpha=0.025):
    out = {}
    keys = sorted({k for m in maps if m for k in m})
    for k in keys:
        out['|'.join(k)] = {s_: int(sum(1 for m in maps if m and m[k][s_] < alpha)) for s_ in STATS}
    return out, sum(1 for m in maps if m is None)


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


blind = [one_map(reader(1000 + i, ink_gain=0.0)) for i in range(200)]
fal, fal_none = tally(blind)
print('false done', flush=True)
pw25 = [one_map(reader(1400 + i, ink_gain=2.5)) for i in range(50)]
pw40 = [one_map(reader(1300 + i, ink_gain=4.0)) for i in range(50)]
p25, _ = tally(pw25)
p40, _ = tally(pw40)
far = [one_map(reader(1500 + i, ink_gain=4.0), far_only=True) for i in range(50)]
pfar, _ = tally(far)
nb = 200 - fal_none
passes = {}
for s_ in STATS:
    ok = True
    for k, v in fal.items():
        lo, hi = cp(v[s_], nb)
        ok &= lo <= 0.025
    passes[s_] = ok
mean_pow = {s_: float(np.mean([v[s_] for v in p25.values()])) for s_ in STATS}
mean_pow40 = {s_: float(np.mean([v[s_] for v in p40.values()])) for s_ in STATS}
cands = [s_ for s_ in STATS if passes[s_]]
choice = None
if cands:
    best = max(mean_pow[s_] for s_ in cands)
    tied = [s_ for s_ in cands if best - mean_pow[s_] <= 1 / 6]   # within 1 reader of 300 = 1/6 reader per condition mean
    if len(tied) > 1:
        b40 = max(mean_pow40[s_] for s_ in tied)
        tied = [s_ for s_ in tied if b40 - mean_pow40[s_] <= 1 / 6]
    pref = ['S3_excesscount', 'S4_pooledz', 'S2_meanrate', 'S1_ratio']
    choice = sorted(tied, key=pref.index)[0]
res = {'rule_file_md5': __import__('hashlib').md5(open(f'{HERE}/STATCHOICE.md', 'rb').read()).hexdigest(),
       'blind_maps_usable': nb, 'false_rejections': {k: {s_: [v[s_], [round(x, 4) for x in cp(v[s_], nb)]] for s_ in STATS} for k, v in fal.items()},
       'passes': passes, 'power_gain2.5_of50': p25, 'power_gain4.0_of50': p40, 'mean_power_gain2.5': mean_pow,
       'mean_power_gain4.0': mean_pow40, 'print_only_far_from_labels_inkonly_rejections_of50': pfar, 'choice': choice}
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('passes', 'mean_power_gain2.5', 'mean_power_gain4.0', 'choice')}, indent=1))
