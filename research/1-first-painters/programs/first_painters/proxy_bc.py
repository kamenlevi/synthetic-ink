"""Payoff proxy, reading of readers B and C from STEP 0 (the judge the test rulesdb08b section 1 and (14a) 5eb2c7c3; the checker's 13:31 check). Must be filed and checked before any B or C result is read.
Unchanged and imported: score, levels, seeds and bootstrap of code/proxy/analyze.py; the surface components and clean test windows of code/proxy_clean.py, minus the 2 windows of cell 1A that a planting window
overlaps >= 1 % in the reverse direction (WINCLEAN_REV_1215.json; the checker 13:43): 227 windows.
Baseline = arm STEP0, the untouched argus3 (for C this is argus3's own last layer), paired: same letters, blank px, components and bootstrap draws.
A bin counts at 4x only if, one-sided 95 % bounds, R = REAL's gain over step 0 (point estimate):
  (a) lower bound of REAL's gain > +.02   (b) upper bound of NULL's change < R/3   (b') lower bound of NULL's change > -R/3   (c) lower bound of REAL's slope > 0 (batch only)
FLAG: lower bound of a NULL's change > 0. The whole ground decides; the tagged subsets and everything against measured chance are report-only.
TAGS: 'argus3 in-sample' if the window's segment is in argus3's listed corpus, or the window shares >= 1 % of its own surface with a member segment, or any member window shares >= 1 % of its surface with it. Else 'outside argus3's listed corpus'.
Power line: P(b) and P(b and b') if the null's true change were 0, from R and the standard error of NULL's change.
"""
import sys, os, json, math, hashlib, importlib.util
ARG = sys.argv[1:]; S = 'LABS/first_painters/'; F = 'LABS/TUNERS'; SN = 'LABS/READERWORK/inv/rv2idx/SEGNAMES.txt'; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{S}/data/WINCLEAN_REV_1215.json': '9d02ad388df10291497c501701b3621c', f'{S}/code/proxy/analyze.py': 'efe72f1f4416944f12092bbb2c3c4503', f'{S}/code/proxy/px.py': '67bb90da11c0e5d52b5a8e9c57cb98b3', f'{S}/code/proxy_clean.py': 'a07e8b4a34d72684ef82cb8dfb110a6f', f'{S}/data/SURFCOMP_240.json': 'f2f2a8d2cbccda49b9c718f1946a3a88', f'{S}/data/WINCLEAN_1215.json': '92163d2e81c3f9f9e3df39e431e66d5a',
       SN: '9e7526f44948e23ea19f74651ebf25da', f'{F}/code/winleak.py': '22296baced27592c3518c00b139ee55a', f'{F}/data/WINHITS_00P2.npz': '91f55928ca96fa80f40e65194c96f451', f'{F}/data/WINHITS_0139.npz': '8d119b5d82d1137da909fec189ba0f5c', f'{F}/data/WINHITS_0814.npz': 'd9800b1b16251192cc5b4584d81ff5a1'}
for _p, _m in PIN.items(): assert md5(_p) == _m, f'{_p}: md5 changed'
sys.path.insert(0, f'{S}/code'); sys.argv = ['proxy_clean.py', 'import']; import proxy_clean as pc; sys.argv = ['proxy_bc.py'] + ARG; an, px = pc.an, pc.px
import numpy as np
_s = importlib.util.spec_from_file_location('winleak', f'{F}/code/winleak.py'); winleak = importlib.util.module_from_spec(_s); _s.loader.exec_module(winleak)
GMIN, TOL, SHARE = .02, 1 / 3, .01; IN, OUT_ = 'argus3 in-sample', "outside argus3's listed corpus"; fm = an.fm; COMP = json.load(open(pc.CF)); _J = json.load(open(f'{S}/data/WINCLEAN_1215.json'))['proxy']
WIN = {w['win']: w for w in json.load(open(f'{px.PK}/MANIFEST.json'))['windows']}
_RV = json.load(open(f'{S}/data/WINCLEAN_REV_1215.json'))['proxy']; DROP = {c: {w for w, v in _J[f'{c}_win']['test_vs_plant'].items() if v >= SHARE} | {w for w, v in _RV[c].items() if v >= SHARE} for c in pc.P['cells']}; KEPT = {c: [n for n in WIN if WIN[n]['seg'] in q['test_segs'] and n not in DROP[c]] for c, q in pc.P['split']['cells'].items()}
MEM = {l.strip().split(',')[1][:14] for l in open(SN) if ',' in l}
def both(L, key):
    """(largest share of the window's own surface within 4 vox of one member segment, largest share of a member window's surface within 4 vox of the window)"""
    own = max(L.share(key, [m]) for m in L.segs if m in MEM and m != key[0]); j = L.id[key]; h = L.h[L.h[:, 2] == j]; rev = 0.
    for i in np.unique(h[:, 0]):
        if L.segs[L.cells[i][0]] in MEM: rev = max(rev, len(np.unique(h[h[:, 0] == i, 1])) / max(int(L.npt[i]), 1))
    assert np.isfinite(own); return own, rev
def make_tags():
    L = {k: winleak.Leak(k) for k in ('0139', '0814', '00P2')}; T = {}
    for n, w in WIN.items():
        if w['seg'] in MEM: T[n] = (IN, 'by name')
        else: o, r = both(L[w['sample'][-4:]], (w['seg'], w['y0'], w['x0'])); T[n] = (IN, 'own surface' if o >= SHARE else 'member window only') if max(o, r) >= SHARE else (OUT_, '')
    return T
class Sub(dict):
    """component of every window, but only the components of the subset are resampled"""
    def __init__(s, comp, keep): super().__init__(comp); s.v = [comp[n] for n in keep]
    def values(s): return s.v
class Look(an.Read):
    """analyze.Read on a set of windows (None = the whole ground, exactly as proxy_clean.py stage1)"""
    def __init__(s, P, R, keep=None):
        pc.patch(COMP, DROP) if keep is None else pc.patch(Sub(COMP, keep), {c: set(WIN) - set(keep) for c in DROP}); s.t = an.tab; super().__init__(P, R)
    def __call__(s, *a): an.tab = s.t; return super().__call__(*a)
    def ch(s, arm, n, b, w='u_auc'): return s(arm, w, n, b) - s('STEP0', w, n, b)                            # change from step 0, paired
    def size(s, b):
        N = sum(s.t(s.R, 'STEP0', 0, 0, [c], 'u_auc')[1][:, b] for c in s.cells); return int(N.sum()), int((N > 0).sum())
def power(R, se):
    """P(b), P(b and b') for a null whose true change is 0"""
    p = lambda x: .5 * (1 + math.erf(x / math.sqrt(2))); z = R * TOL / max(se, 1e-9) - 1.645; return p(z), max(0., 2 * p(z) - 1)
def records(P, name, rd, amounts):
    assert rd in ('B', 'C'), 'REFUSED: readers B and C only (reader A is read against chance)'; R = {k: v for k, v in an.load(P, f'{name}_{rd}').items() if k[2] in amounts or k[0] == 'STEP0'}; cells = list(P['cells']); assert all(('STEP0', c, 0, 0) in R for c in cells), 'REFUSED: no STEP0 record for every cell'
    for (a, c, n, s), r in R.items():
        z = R['STEP0', c, 0, 0]; assert all(np.array_equal(r[k], z[k]) for k in ('wins', 'u_win', 'u_tmed', 'w_nb')), f'REFUSED: {a} {c} n{n} s{s} and STEP0 differ in windows, letters or blank px'
    return R
def verdict(E, nu, n, b, slope):
    """rules of one bin with one null"""
    B = (b,); g, u = E.ci(E.ch('REAL', n, B)), E.ci(E.ch(nu, n, B)); t = dict(a=bool(g['lb'] > GMIN), b=bool(u['ub'] < g['v'] * TOL), b2=bool(u['lb'] > -g['v'] * TOL)); tx = lambda k: 'MET' if t[k] else 'NOT MET'; p1, p2 = power(g['v'], u['se'])
    print(f"   REAL over step 0 {fm(g)} | {nu} over step 0 {fm(u)}"); s = ''
    if slope: sl = E.ci(E.slope(lambda m: E.ch('REAL', m, B))); t['c'] = bool(sl['lb'] > 0); s = f" | (c) REAL per doubling {fm(sl)}, lower bound {sl['lb']:+.3f} > 0: {tx('c')}"
    print(f"   (a) lower bound {g['lb']:+.3f} > +{GMIN}: {tx('a')} | (b) NULL upper bound {u['ub']:+.3f} < {g['v'] * TOL:+.3f}: {tx('b')} | (b') NULL lower bound {u['lb']:+.3f} > {-g['v'] * TOL:+.3f}: {tx('b2')}{s}")
    print(f"   power if the null's true change is 0 (R {g['v']:+.3f}, SE {u['se']:.3f}): P(b) {p1:.2f}, P(b and b') {p2:.2f} | R needed for 80 %: (b) {3 * u['se'] * (1.645 + .842):.3f}, both {3 * u['se'] * (1.645 + 1.282):.3f}" + (' | a FAIL of (b) or (b\') here can be noise' if p2 < .8 and not (t['b'] and t['b2']) else '')); return t
def chance(E, arms, n, b):
    for a in arms: print(f"   [comparison only, against measured chance] {a}: AUC {E(a, 'u_auc', n, (b,))[E.k]:.3f}, chance {E(a, 'u_auc0', n, (b,))[E.k]:.3f}, over chance {fm(E.ci(E.gain(a, n, (b,))))} | recovery at 5 % FPR {E(a, 'u_r05', n, (b,))[E.k]:.3f} (chance {E(a, 'u_r0', n, (b,))[E.k]:.3f}) | LEG70 {E(a, 'u_leg', n, (b,))[E.k]:.3f} (chance {E(a, 'u_leg0', n, (b,))[E.k]:.3f})")
def looks(P, R):
    T = make_tags(); k = sorted({n for q in KEPT.values() for n in q}); sub = {t: [n for n in k if T[n][0] == t] for t in (IN, OUT_)}; print(f'proxy_bc.py {md5(os.path.abspath(__file__))[:8]} | test windows {len(k)}, G = {len({COMP[n] for n in k})} | ' + ' | '.join(f'{t}: {len(v)} windows, G = {len({COMP[n] for n in v})}' for t, v in sub.items())); return Look(P, R), {t: Look(P, R, v) for t, v in sub.items() if v}
def subsets(E, Es, arms, n, b):
    print(f'   letters {E.size(b)[0]}, G = {E.size(b)[1]} (whole ground, decides)')
    for t, e in Es.items():
        N, G = e.size(b); print(f'   [{t}, report only] letters {N}, G = {G}: ' + (' | '.join(f'{a} over step 0 {fm(e.ci(e.ch(a, n, (b,))))}' for a in arms) + f" | step 0 AUC {e('STEP0', 'u_auc', n, (b,))[e.k]:.3f}" if G > 1 else 'too few components for an interval'))
def learned(E, nu, n, b): t = E.ci(E(nu, f"e_{nu.split('_', 1)[1]}_after", n, b) - .5); return f"{nu} learned its own task: {'yes' if t['lb'] > 0 else 'NOT SHOWN'} (planted control, rank over .5: {fm(t)}; all windows)"
def stage1(P, rd):
    n = P['N4']; R = records(P, 'ladder', rd, (n,)); assert {k[0] for k in R} == {'REAL', 'NULL_tp', 'STEP0'} and len(R) == 2 * len(P['cells']) * 3 + len(P['cells']), 'REFUSED: stage 1 = REAL and NULL_tp, 4 cells, 3 seeds, plus STEP0'
    E, Es = looks(P, R); assert E.k == 3; print(f'STAGE 1, reader {rd}, {n} crops per cell, measured from STEP 0. Nothing here is on synthetic ink.'); o = {}
    for b in range(3):
        print(f'== {px.BINS[b]}'); t = o[px.BINS[b]] = verdict(E, 'NULL_tp', n, b, False); t['go'] = all(t.values()); t['flag'] = bool(E.ci(E.ch('NULL_tp', n, (b,)))['lb'] > 0); print(f"   -> {'goes on' if t['go'] else 'failed'}" + (' | FLAG: the null-trained reader reads real ink better than step 0' if t['flag'] else '')); subsets(E, Es, ('REAL', 'NULL_tp'), n, b); print('   ' + learned(E, 'NULL_tp', n, (b,))); chance(E, ('REAL', 'NULL_tp', 'STEP0'), n, b)
    ok = [b for b in px.BINS if o[b]['go']]; json.dump({'reader': rd, 'pass': ok, 'rule': 'the judge (14) section 1, from STEP 0', 'bins': o, 'code': md5(os.path.abspath(__file__))}, open(f"{P['dir']}/runs/STAGE1_{rd}.json", 'w')); print('bins that go on:', ok or f'none: reader {rd} has failed, go to the next one'); return o
def ground(P): return hashlib.md5('\n'.join(f'{c} {w}' for c in P['cells'] for w in sorted({x[k] for x in P['cells'][c]['items'] for k in ('host', 'win')})).encode()).hexdigest()
def batch(P, name, rd):
    s1 = json.load(open(f"{P['dir']}/runs/PILOT_{rd}.json"))['s1']; A = [s1, 2 * s1, 4 * s1]; R = records(P, name, rd, A); arms = sorted({k[0] for k in R} - {'STEP0'}); fams = sorted({a.split('_', 1)[1] for a in arms if '_' in a}); E, Es = looks(P, R); top = A[2]; o = {}
    assert E.A == A and E.k >= 3 and 'REAL' in arms and fams and all(f'NULL_{f}' in arms for f in fams) and len(R) == len(arms) * len(E.cells) * 3 * E.k + len(E.cells), 'REFUSED: incomplete batch'
    print(f"BATCH {name}, reader {rd}, amounts {A} | planting ground (window list: hosts, negatives, real source windows) md5 {ground(P)}, plan {P['md5']}"); print('REAL level (AUC) at 4x: ' + ' | '.join(f"{px.BINS[b]} {fm(E.ci(E('REAL', 'u_auc', top, (b,))))}, G = {E.size(b)[1]}" for b in range(3)))
    near = sum(_J[f'{c}_win']['test_vs_gen'].get(n, 0) >= SHARE for c in KEPT for n in KEPT[c])
    for f in fams:
        nu, sy = f'NULL_{f}', f'SYN_{f}'; has = sy in arms; print(f'\n#### family {f}'); cnt = []; q = o[f] = {}
        if has: print(f"NOTE filed (14a): {near} of {sum(map(len, KEPT.values()))} test windows share >= 1 % with the split's generator windows (gen_segs). If this family's generator was trained on those, its score needs a cleaner test set. This file does not drop them.")
        for b in range(3):
            print(f'== {px.BINS[b]}'); t = q[px.BINS[b]] = verdict(E, nu, top, b, True); t['counts'] = all(t.values()); cnt += [b] * t['counts']; t['flag'] = [n for n in A if E.ci(E.ch(nu, n, (b,)))['lb'] > 0]; print(f"   -> {'COUNTS' if t['counts'] else 'DOES NOT COUNT: ranked by D3 in this bin'}" + (f" | FLAG: {nu} reads real ink better than step 0 at n = {t['flag']}" if t['flag'] else ''))
            for a in ('REAL', nu) + ((sy,) if has else ()): print(f'   {a} over step 0: ' + ' | '.join(f'n{n} {fm(E.ci(E.ch(a, n, (b,))))}' for n in A))
            if has: t['own'] = E.ci(E.ch(sy, top, (b,)))
            subsets(E, Es, ('REAL', nu) + ((sy,) if has else ()), top, b); chance(E, ('REAL', nu) + ((sy,) if has else ()) + ('STEP0',), top, b)
        print(learned(E, nu, top, (0, 1, 2)))
        if has and cnt:
            for B in [(x,) for x in cnt] + ([tuple(cnt)] if len(cnt) > 1 else []):
                sc = lambda e: (lambda n: e.ch(sy, n, B) - e.ch(nu, n, B)); nm = '+'.join(px.BINS[x] for x in B); print(f'SCORE (SYN - NULL, both from step 0, so the baseline cancels) {nm}: ' + ' | '.join(f'n{n} {fm(E.ci(sc(E)(n)))}' for n in A) + f' | per doubling {fm(E.ci(E.slope(sc(E))))} | {sy} over step 0 at 4x {fm(E.ci(E.ch(sy, top, B)))} (development number, not a pass rule)')
                for t, e in Es.items(): print(f'   [{t}, report only] at 4x {fm(e.ci(sc(e)(top)))}' if all(e.size(x)[1] > 1 for x in B) else f'   [{t}] too few components')
            B = tuple(cnt); h = E.ci(E(sy, 'u_auc', top, B) - E(sy, f'e_{f}_after', top, B)); fa = {n: E(sy, 'w_blob', n, (0,))[E.k] / max(E('REAL', 'w_blob', n, (0,))[E.k], 1e-9) for n in A}; print('real ink minus its own null planted on held-out windows', fm(h), '| letter-size false blobs on blank, ratio to REAL', {n: round(float(x), 2) for n, x in fa.items()}, 'FLAG > 1.5' if fa[top] > 1.5 else '')
        elif has: print('no bin counts: this family is ranked by D3, not by the proxy')
    for a in arms: w = np.concatenate([R[a, c, top, s]['w_fx'][[str(x) not in DROP[c] for x in R[a, c, top, s]['wins']]] for c in E.cells for s in E.seeds]); print(f'false-positive area on blank, threshold from other groups (nominal .05), {a}: mean {w.mean():.3f}, 90th pct {np.percentile(w, 90):.3f}, worst window {w.max():.3f}')
    return o
if __name__ == '__main__':
    px.guards()
    if ARG[:1] == ['tags']:
        T = make_tags(); import collections; k = {n for q in KEPT.values() for n in q}; print('240 windows', dict(collections.Counter(T.values()))); print('test windows', len(k), dict(collections.Counter(T[n] for n in k))); sys.exit()
    assert len(ARG) >= 2 and ARG[-2] == '--filed' and ARG[-1], 'REFUSED: file this script with the checker first (--filed ID)'; a = ARG[:-2]; assert (a[0], len(a)) in (('stage1', 2), ('batch', 3)), __doc__; print('filed as', ARG[-1]); dict(stage1=stage1, batch=batch)[a[0]](pc.P, *a[1:])
