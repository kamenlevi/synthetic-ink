"""lab proximity (the test rulesd623, section 1): does the MB - RH / MB - RQ loss sit at test places whose nearest training windows were removed?
Saved scores only (MR2CPU 30f3bff4, RHCPU 88473754, CASE3CPU 906be021), CPU, report-only.  PF0_PROXIMITY.md fixes every choice below.

  --dry : the pre-run proofs only (inputs exercise the test; synthetic positive / null controls). No real near - far value is computed or printed.
"""
import sys, json, os, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import common as K
D = 'LABS/first_painters/data'; MAN, SPL = f'{D}/cgen5/pack/MANIFEST_V5.json', f'{D}/a3speed/kit_real_v3/SPLIT3.json'
assert K.md5(SPL) == '9a50c243ad3e181ed336c78768dbcb63'
NB, NP, RNG_B, RNG_P = 4000, 1000, 207, 2070
ME = K.md5(os.path.abspath(__file__))

def geometry(src):
    M = {q['win']: q for q in json.load(open(MAN))['windows']}; SP = json.load(open(SPL))['cells']['0B']
    assert set(src) <= set(SP['train']), 'src not inside cell 0B training'; assert not set(src) & set(SP['test'])
    return M, sorted(SP['test'])

def kept_sets(src):
    s = sorted(src); return {'RH': set(s[::2]), 'RQ': set(s[::4])}            # train3arms14 half() / quarter()

def place_tables(M, test, src, places):
    """per test place: its test windows; its nearest same-segment src windows (corner distance, ties all kept); same-segment src windows with distances"""
    P = {}
    for p in places:
        tw = [x for x in test if M[x]['comp'] == p]; segs = {M[x]['seg'] for x in tw}
        cand = [(min(np.hypot(M[x]['y0'] - M[w]['y0'], M[x]['x0'] - M[w]['x0']) for x in tw if M[x]['seg'] == M[w]['seg']) / 1024., w) for w in src if M[w]['seg'] in segs]
        dmin = min((c[0] for c in cand), default=None); P[p] = dict(test_windows=tw, same_seg=cand, nearest=[w for d, w in cand if d == dmin], dmin=dmin)
    return P

def labels(P, places, kept):
    """near_A(t) = 1 if at least half of t's nearest same-segment src windows are NOT in A's kept set; -1 = UNPAIRED (no same-segment src window)"""
    return np.array([-1 if not P[p]['nearest'] else int(np.mean([w not in kept for w in P[p]['nearest']]) >= .5) for p in places])

def share(P, places, kept):
    return np.array([np.nan if not P[p]['same_seg'] else np.mean([w not in kept for d, w in P[p]['same_seg']]) for p in places])

def dist_removed(P, places, kept):
    return np.array([min((d for d, w in P[p]['same_seg'] if w not in kept), default=np.inf) for p in places])

class Stat:
    """place means of seed-mean letter values (read_mix.est's form); groups weigh places by sqrt(letters) x redraw counts"""
    def __init__(s, vals, place, places):
        s.places = places; s.g = np.searchsorted(places, place); s.nl = np.bincount(s.g, minlength=len(places)); s.vals = vals   # vals: arm -> (seeds, letters)
    def pmeans(s, arm, si=None):
        V = s.vals[arm] if si is None else s.vals[arm][si]; return np.bincount(s.g, np.nanmean(V, 0), len(s.places)) / np.maximum(s.nl, 1)
    def gmean(s, pm, sel, wp):
        w = np.sqrt(s.nl) * wp * sel; return np.nan if w.sum() == 0 else (w * pm).sum() / w.sum()
    def delta(s, lab, si=None, wp=None, arms=('RH', 'RQ'), parts=False):
        wp = np.ones(len(s.places)) if wp is None else wp; t = {}
        for a in arms:
            pm = s.pmeans(a, si); t[a] = s.gmean(pm, lab[a] == 1, wp) - s.gmean(pm, lab[a] == 0, wp)
        v = [t[a] for a in arms if np.isfinite(t[a])]; d = np.mean(v) if v else np.nan
        return (d, t) if parts else d

def boot(st, lab, nb=NB, seed=RNG_B, arms=('RH', 'RQ')):
    rng = np.random.default_rng(seed); B, nn = [], 0; ns = len(K.SEEDS); n = len(st.places)
    for _ in range(nb):
        si = rng.integers(0, ns, ns); wp = np.bincount(rng.integers(0, n, n), minlength=n).astype(float); d = st.delta(lab, si, wp, arms)
        if np.isfinite(d): B.append(d)
        else: nn += 1
    lo, hi = np.percentile(B, [2.5, 97.5]); return float(lo), float(hi), nn

def perm(st, P, places, src, obs, npm=NP, seed=RNG_P):
    """1000 random removal sets of the same sizes, nested like the real ones (RQ kept inside RH kept); proximity recomputed per set; NaN counts as exceeding (conservative)"""
    rng = np.random.default_rng(seed); s = sorted(src); nh, nq = len(s[::2]), len(s[::4]); D_, same = [], 0; real = kept_sets(src); Lr = {a: labels(P, places, real[a]) for a in real}; ham = []
    for _ in range(npm):
        kh = list(rng.choice(s, nh, replace=False)); kq = list(rng.choice(kh, nq, replace=False)); ks = {'RH': set(kh), 'RQ': set(kq)}
        lab = {a: labels(P, places, ks[a]) for a in ks}; D_.append(st.delta(lab) if st is not None else np.nan)
        h = sum(int((lab[a] != Lr[a]).sum()) for a in lab); ham.append(h); same += h == 0
    D_ = np.array(D_); exceed = int(np.sum(~np.isfinite(D_)) + np.sum(D_[np.isfinite(D_)] >= obs)) if obs is not None else None
    return D_, (None if obs is None else (1 + exceed) / (npm + 1)), same, np.array(ham)

def main():
    a = sys.argv[1:]; dry = '--dry' in a; srcf, stem = a[0], a[1]; src = json.load(open(srcf))['src']; M, test = geometry(src)
    J, pl, sc, nmv = K.load_meta(); dec = np.isin(sc, K.DEC); it = {x: K.load_it(x) for x in ('MB', 'RH', 'RQ')}
    vals = {x: it['MB'] - it[x] for x in ('RH', 'RQ')}; k = dec & np.isfinite(vals['RH']).all(0) & np.isfinite(vals['RQ']).all(0)
    out = [f'lab proximity {"DRY (pre-run proofs only)" if dry else "RUN"}  code {ME}  src {K.md5(srcf)} ({len(src)} windows)  scores ' + ' '.join(f'{x} {K.md5(K.FILES[x][0])[:8]}' for x in K.FILES)]
    out.append(f'decider letters {int(k.sum())}, places {len(set(pl[k]))} (0139 + 00P2); 0814 apart')
    # reproduction (required before anything else)
    for x in ('RH', 'RQ'):
        v, lo, hi, n = K.est(vals[x][:, k], pl[k]); out.append(f'REPRO MB - {x} (ii): {v:+.4f} [{lo:+.4f}, {hi:+.4f}] on {n} places, {int(k.sum())} letters')
    places = np.array(sorted(set(pl[k]))); P = place_tables(M, test, src, places); real = kept_sets(src)
    lab_all = {x: labels(P, places, real[x]) for x in real}; paired = lab_all['RH'] >= 0
    out.append(f'removed: RH {len(src) - len(real["RH"])} of {len(src)}, RQ {len(src) - len(real["RQ"])} of {len(src)}; RQ kept inside RH kept: {real["RQ"] <= real["RH"]}')
    out.append(f'places PAIRED (a same-segment src window) {int(paired.sum())} of {len(places)}; UNPAIRED {int((~paired).sum())} (leave the decider; beside)')
    for x in real: out.append(f'  {x}: near {int((lab_all[x] == 1).sum())}, far {int((lab_all[x] == 0).sum())} (paired places)')
    pp = places[paired]; kk = k & np.isin(pl, pp); st = Stat({x: vals[x][:, kk] for x in vals}, pl[kk], pp); lab = {x: lab_all[x][paired] for x in real}
    out.append(f'decider set: {len(pp)} paired places, {int(kk.sum())} letters')
    # PROOF 1: nonzero losses (spread only; no near/far)
    for x in vals:
        pm = st.pmeans(x); out.append(f'PROOF nonzero losses MB - {x}: places with |loss| > 1e-6: {int((np.abs(pm) > 1e-6).sum())} of {len(pm)}; SD across places {np.std(pm):.4f}')
    # PROOF 2: real removal sets differ from random ones
    _, _, same, ham = perm(None, P, pp, src, None)
    out.append(f'PROOF real vs random sets: random sets with near labels identical to the real ones (both arms): {same} of {NP}; Hamming distance (labels differing, both arms, of {2 * len(pp)}) median {np.median(ham):.0f}, 5-95 % {np.percentile(ham, 5):.0f}-{np.percentile(ham, 95):.0f}')
    # PROOF 3: synthetic controls on the same places / seeds / sets (true losses NOT used): positive = +.02 on near places; null = place values shuffled noise
    rng = np.random.default_rng(31)
    for tag, f in (('POSITIVE (+.02 on real-near places, noise SD .015)', lambda x, l: .02 * (l == 1) + rng.normal(0, .015, len(l))), ('NULL (noise SD .015 only)', lambda x, l: rng.normal(0, .015, len(l)))):
        syn = {}
        for x in vals:
            pv = f(x, lab[x]); syn[x] = np.repeat(pv[st.g][None, :], len(K.SEEDS), 0) + rng.normal(0, .005, (len(K.SEEDS), st.g.size))
        s2 = Stat(syn, pl[kk], pp); d = s2.delta(lab); lo, hi, _ = boot(s2, lab, nb=1000); _, p, _, _ = perm(s2, P, pp, src, d, npm=300)
        out.append(f'PROOF synthetic {tag}: near - far {d:+.4f} [{lo:+.4f}, {hi:+.4f}], permutation p {p:.3f} -> {"SHOWN" if lo > 0 and p <= .05 else "NOT SHOWN"}')
    R = dict(code=ME, src=src, src_md5=K.md5(srcf), places=pp.tolist(), unpaired=places[~paired].tolist(), labels={x: lab[x].tolist() for x in lab}, nearest={p: P[p]['nearest'] for p in pp}, dmin={p: P[p]['dmin'] for p in pp})
    if dry:
        out.append('DRY: no real near - far computed.'); open(stem + '_DRY.txt', 'w').write('\n'.join(out) + '\n'); json.dump(R, open(stem + '_DRY.json', 'w'), indent=1); print('\n'.join(out)); return
    # THE DECIDER
    d, parts = st.delta(lab, parts=True); lo, hi, nn = boot(st, lab); Dp, p, _, _ = perm(st, P, pp, src, d)
    word = 'PROXIMITY SHOWN' if lo > 0 and p <= .05 else 'PROXIMITY NOT SHOWN'
    out.append(f'DECIDER near - far (mean of RH and RQ terms), (ii) letters: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] ({nn} draws with an empty group dropped); permutation p {p:.4f} (rank among {NP} random sets; null median {np.nanmedian(Dp):+.4f}, 95th pct {np.nanpercentile(Dp, 95):+.4f})')
    out.append(f'  terms: RH {parts["RH"]:+.4f}, RQ {parts["RQ"]:+.4f}')
    out.append(f'WORD: {word}')
    R |= dict(decider=dict(value=d, lo=lo, hi=hi, p=p, terms=parts, word=word, dropped=nn), null=Dp.tolist())
    # BESIDE, no word
    for x in ('RH', 'RQ'):
        lo_, hi_, _ = boot(st, lab, arms=(x,)); out.append(f'BESIDE, no word: {x} alone near - far: {parts[x]:+.4f} [{lo_:+.4f}, {hi_:+.4f}]')
    scp = np.array([sc[pl == q][0] for q in pp])
    for s_ in K.DEC:
        m = scp == s_
        if m.sum() < 3: out.append(f'BESIDE, no word: {s_} alone: too few places ({int(m.sum())})'); continue
        ss = Stat({x: st.vals[x][:, np.isin(st.g, np.flatnonzero(m))] for x in vals}, pl[kk][np.isin(st.g, np.flatnonzero(m))], pp[m]); lb = {x: lab[x][m] for x in lab}
        dd = ss.delta(lb)
        if np.isfinite(dd): l2, h2, _ = boot(ss, lb); out.append(f'BESIDE, no word: {s_} alone near - far: {dd:+.4f} [{l2:+.4f}, {h2:+.4f}], {int(m.sum())} places')
        else: out.append(f'BESIDE, no word: {s_} alone: a group is empty')
    from scipy.stats import spearmanr
    rows = []
    for x in ('RH', 'RQ'):
        pm = st.pmeans(x); sh = share(P, pp, real[x]); dr = dist_removed(P, pp, real[x]); r1 = spearmanr(pm, sh); r2 = spearmanr(pm, np.where(np.isfinite(dr), dr, 99))
        out.append(f'BESIDE, no word: MB - {x} vs same-segment removed share: Spearman {r1.statistic:+.3f} (p {r1.pvalue:.3f}); vs distance to nearest removed window: {r2.statistic:+.3f} (p {r2.pvalue:.3f}), {len(pp)} places')
        rows += [dict(place=q, scroll=str(scp[i]), arm=x, loss=float(pm[i]), letters=int(st.nl[i]), near=int(lab[x][i]), share=float(sh[i]), dist_removed=float(dr[i]), dmin=P[q]['dmin']) for i, q in enumerate(pp)]
    # RH vs RQ: RQ's extra removals (kept by RH, removed by RQ) nearest or not
    xtra = np.array([int(lab['RQ'][i] == 1 and lab['RH'][i] == 0) for i in range(len(pp))]); pd = st.pmeans('RQ') - st.pmeans('RH')
    g1, g0 = st.gmean(pd, xtra == 1, 1), st.gmean(pd, xtra == 0, 1); out.append(f'BESIDE, no word: (MB - RQ) - (MB - RH) on places whose nearest window RQ alone removed ({int(xtra.sum())}) {g1:+.4f} vs the rest ({int((xtra == 0).sum())}) {g0:+.4f}')
    up = places[~paired]
    if len(up):
        ku = k & np.isin(pl, up); out += [f'BESIDE, no word: UNPAIRED places ({len(up)}) MB - {x}: {K.est(vals[x][:, ku], pl[ku])[0]:+.4f}' for x in vals]
    # 0814 apart, no word
    ka = (sc == K.APART) & np.isfinite(vals['RH']).all(0) & np.isfinite(vals['RQ']).all(0); pa = np.array(sorted(set(pl[ka]))); Pa = place_tables(M, test, src, pa); la = {x: labels(Pa, pa, real[x]) for x in real}
    out.append(f'BESIDE, no word: 0814 apart: {len(pa)} places; near RH {int((la["RH"] == 1).sum())}, near RQ {int((la["RQ"] == 1).sum())}, unpaired {int((la["RH"] < 0).sum())}')
    pa2 = pa[la['RH'] >= 0]
    if len(pa2) >= 2:
        ka2 = ka & np.isin(pl, pa2); sa = Stat({x: vals[x][:, ka2] for x in vals}, pl[ka2], pa2); out.append(f'BESIDE, no word: 0814 apart near - far: {sa.delta({x: la[x][la["RH"] >= 0] for x in la})}')
    json.dump(rows, open(stem + '_places.json', 'w'), indent=1)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for i, x in enumerate(('RH', 'RQ')):
            r = [q for q in rows if q['arm'] == x]; c = ['tab:red' if q['near'] else 'tab:blue' for q in r]
            ax[i].scatter([q['share'] for q in r], [q['loss'] for q in r], s=[6 * np.sqrt(q['letters']) for q in r], c=c, alpha=.7); ax[i].axhline(0, c='k', lw=.5)
            ax[i].set_xlabel('same-segment training windows removed (share)'); ax[i].set_ylabel(f'MB - {x} (ii), place mean'); ax[i].set_title(f'{x}: red = nearest window removed')
        fig.tight_layout(); fig.savefig(stem + '_scatter.png', dpi=110)
    except Exception as e: out.append(f'(scatter not drawn: {e})')
    open(stem + '.txt', 'w').write('\n'.join(out) + '\n'); json.dump(R, open(stem + '.json', 'w'), indent=1); print('\n'.join(out))

if __name__ == '__main__': main()
