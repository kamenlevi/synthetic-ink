"""STEP 1b (filed version: SHIFT decides; FOLLOWS version 1 FAILED its rehearsal, so it is computed only in rehearsals with --follows, never on real letters): DOES REAL INK SHIFT THE PAPYRUS' SURFACE, AND DOES IT FOLLOW THAT SURFACE PX BY PX? (PF0_SURFACE.md) CT values only, NO READER; the letters, windows and bare spots of detail_ct.py (step 1). Any paint built from it is for 1A / 1B readers only.
EXPECTED BARE PAPYRUS under an outline K: per layer, the papyrus 8 to 24 px outside K (no teacher ink within 8 px of it), carried in by a normalised Gaussian of 5, 8 or 12 px; which one is picked by the program from BARE SPOTS ONLY (smallest spread of SHIFT between spots of one letter, divided by the root of the number of letters that width can serve), letters of the other two are not printed. The ink's own px are never used to find the surface. Needs 400 flank px and 95 % of the core covered. Same rule for letters and bare spots.
GAPS: a letter or bare spot with any px of value 0 (no data) in layers 2 to 14 within 3 px of its core or in its flanks is left out, letters and bare spots alike (step 1's fault, 22:50).
FIT in the core (3 px or more inside K), layers 2 to 14, all px together: CT - expected = offset + gain x (expected - its layer mean) + SHIFT x (-d/dz expected) + BROAD x d2/dz2 expected. SHIFT in layers, + = towards higher layer numbers. Spots whose expected papyrus has too little depth slope (rms of d/dz under SLOPE IQR a layer) are left out and counted, letters and bare spots alike.
VALUE of a letter = its coefficient minus the mean of its bare spots' (MATCHED, NEAR). Places sqrt(letters), as proof3d.est, 98.75 % ends.
FACES (the checker, 00:17): SHIFT is fitted again on the layers below and above the expected papyrus' centre, px by px. SHIFTED counts as RELIEF only when both faces move alike; one face alone = INK ON ONE FACE (a deposit), and nothing is added to the paint for it.
WORDS for SHIFT, 0814 decides: SHIFTED = both ranges without 0 on the same side and 0.05 layers or more | NO SHIFT = MATCHED range within +-0.10 | NOT SHOWN | under 6 places TOO FEW. GAIN, OFFSET, BROAD report-only.
CONTROLS on bare spots (first spot against the others): SHAM takes in 0 (99.4 % ends, four such lines) | UP / DOWN the crop's values moved by +-0.25 layers under the outline: both must be seen with the right sign, .15 to .35 from the sham's value | BLUR across layers (quarter, half, quarter) and FLAT (+.068 IQR): must stay within +-0.05 of the sham's value. A failed control = no word.
FOLLOWS (words report-only): does the ink's own depth move with the papyrus px by px? T = mean depth profile of (CT - expected), letters minus bare spots, from the OTHER places. SLOPE = regression of a spot's (CT - expected) on T moved by the local height of the EXPECTED papyrus (flanks only, spot's mean removed), each layer's mean removed, beside a second term for the papyrus' own height error (its depth slope x the local height, so a host's own surface can't pass for ink): 0 = one depth for the whole letter, 1 = locked.
 YARDSTICK, through the same code, on the letter's own first MATCHED bare spot: T planted at one depth, 3 x T at one depth (bright), T LOCKED to that spot's TRUE height (its own CT, which no ink covers), T locked upside down. Errors of the expected height pull the slope of the locked plant below 1, so real ink is measured on that scale: CAL = (letter - bare) / (locked - bare), 95 % by redrawing places together.
 FOLLOWS: CAL's lower end above .5 | ONE DEPTH: CAL inside +-.2 | else INCONCLUSIVE. No word if the locked plant isn't above bare, the upside-down one not below, or the bright one more than .1 off.
 ERROR of the expected height on bare spots, and the ink's profile by layer measured from the expected papyrus height, are printed.

       ... --made SHIFT [--plant one|locked|face] [--world N]      rehearsal (face: the checker's faint ink, .1 IQR, 1 layer wide, 2.5 layers below the papyrus' centre, no shift): invented papyrus with an undulating surface; under the letters its surface is moved by SHIFT layers"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, detail_ct as D, away_spots as AS, train3d as T3; from scipy import ndimage as ndi, stats; from collections import defaultdict
stop, md5, cg5 = D.stop, D.md5, AS.cg5; SLOPE = .03; LZ = slice(2, 15); N = ('OFFSET', 'GAIN', 'SHIFT', 'BROAD', 'LOWER FACE', 'UPPER FACE'); DEEP = defaultdict(int)
SIG = (5., 8., 12.)
def expected(v, K, sd, ok, sg):
    fl = ((sd > 8) & (sd <= 24) & ok).astype(np.float32); z0 = (v[LZ] <= 0).any(0)
    if fl.sum() < 400 or (z0 & ((sd <= 0) | (fl > 0))).any(): return None
    w = cv2.GaussianBlur(fl, (0, 0), sg); core = sd <= -3
    if (w[core] > 1e-4).mean() < .95: return None
    return np.stack([cv2.GaussianBlur(x * fl, (0, 0), sg) for x in v]) / np.maximum(w, 1e-6)
def fit(v, P, core, iqr):
    d1 = np.gradient(P, axis=0); d2 = np.gradient(d1, axis=0); s = (LZ, core); r = ((v - P)[LZ][:, core] / iqr).ravel(); p = P[LZ][:, core] / iqr
    if np.sqrt((d1[LZ][:, core] ** 2).mean()) / iqr < SLOPE: return None
    A = np.stack([np.ones(p.size), (p - p.mean()).ravel(), -d1[LZ][:, core].ravel() / iqr, d2[LZ][:, core].ravel() / iqr], 1); co = np.linalg.lstsq(A, r, rcond=None)[0]
    lo = (np.arange(17.)[LZ][:, None] < height(P)[core][None]).ravel(); fa = [np.linalg.lstsq(A[q], r[q], rcond=None)[0][2] if q.sum() > 20 else np.nan for q in (lo, ~lo)]      # the checker's face lines: SHIFT fitted on the layers below / above the expected papyrus' centre, px by px
    return np.r_[co, fa]
def moved(v, t, w):
    """values moved by t layers towards higher layers under the soft outline w; cubic"""
    return (v + (ndi.shift(v, (t, 0, 0), order=3, mode='nearest') - v) * w).astype(np.float32)
def height(P): q = np.clip(P - np.percentile(P, 25), 0, None); return (q * np.arange(17.)[:, None, None]).sum(0) / np.maximum(q.sum(0), 1e-6)
def lin(x, g, lv=.9875):
    """mean, range, letters, places as proof3d.est; the range widened from the normal to Student's t with places - 1 (9 places are few)"""
    r = D.est(x, g, lv); m, a, b = (float(np.log(z)) for z in r[:3]); k = stats.t.ppf((1 + lv) / 2, max(r[4] - 1, 1)) / stats.norm.ppf((1 + lv) / 2); return [m, m - k * (m - a), m + k * (b - m)] + r[3:]
def smooth(v): return np.stack([cv2.GaussianBlur(x, (0, 0), 5.) for x in v])
def lock(T, q): z = np.arange(17.); return np.stack([np.interp(z - u, z, T, 0, 0) for u in q], 1)
def made(shape, rng, pap):
    """invented papyrus: a sheet of 7 layers whose height undulates by about 1.5 layers, fibres, grain"""
    b = lambda s, a: (lambda q: q / q.std() * a)(cv2.GaussianBlur(rng.normal(0, 1, shape[1:]).astype(np.float32), (0, 0), s)); z0 = 7.5 + b(22, 1.2); z = np.arange(17.)[:, None, None]; f = np.stack([cv2.GaussianBlur(rng.normal(0, 1, shape[1:]).astype(np.float32), (0, 0), sigmaX=8, sigmaY=1.5) for _ in range(17)]); f = ndi.gaussian_filter1d(f / f.std(), 1.2, axis=0); return (70 + 90 / (1 + np.exp(-(z - z0 + 3.5) * 1.6)) / (1 + np.exp((z - z0 - 3.5) * 1.6)) + 14 * f).astype(np.float32)
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'out')]; p.add_argument('--test rules', default=''); p.add_argument('--test rules-md5', default=''); p.add_argument('--made', type=float); p.add_argument('--n', type=int, default=11); p.add_argument('--world', type=int, default=8); p.add_argument('--shard', type=lambda q: tuple(map(int, q.split('/')))); p.add_argument('--merge', nargs='+'); p.add_argument('--follows', action='store_true', help='rehearsals only: the FOLLOWS line (version 1 failed its rehearsal; never on real letters)'); p.add_argument('--plant', choices=['one', 'locked', 'face'], help='rehearsal: invented ink of 0.3 IQR at one depth, or locked to the surface'); a = p.parse_args(); M = a.made is not None; os.path.exists(a.out) and stop('read once already'); (M or not a.follows) or stop('FOLLOWS version 1 is for rehearsals only'); md5(a.split) == D.PINS['split'] and md5(a.shares).startswith(D.PINS['shares']) or stop('another split or list')
    if not M: os.path.exists(a.filed) and md5(a.filed) == a.filed_md5 and (lambda t: ('surface_ct.py' in t or 'step 1b' in t.lower()) and 'fold 0' in t)(open(a.filed).read()) or stop('no test rules that names step 1b')
    px = T3.A.frozen()[1]; cv2.setNumThreads(1); SH = json.load(open(a.shares)); keep = {n for n in SH['rows'] if n not in SH['dropped']}; c = json.load(open(a.split))['cells']; len(keep) == 112 and not keep & (set(c['1A']['train']) | set(c['1B']['train'])) or stop('not the 112 windows of fold 0'); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; P = cg5.Pack(a.pack, 0, 'train'); W = sorted([w for w, n in enumerate(P.names) if n in keep], key=lambda w: P.w[w]['sample'] != 'PHerc0814'); W = W[:a.n] if M else W; V = []; left = defaultdict(int); VS, RS, SPREAD = ({s: [] for s in SIG} for _ in range(3)); LEFT = {s: defaultdict(int) for s in SIG}
    W = W[a.shard[0]::a.shard[1]] if a.shard else W
    if a.merge: S_ = [json.load(open(q)) for q in a.merge]; all(s['code'] == md5(os.path.abspath(__file__)) and s['shard'][1] == len(S_) for s in S_) and sorted(s['shard'][0] for s in S_) == list(range(len(S_))) or stop('shards differ or are missing'); W = []
    for w in W:
        n = P.names[w]; sc = P.w[w]['sample']; pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); allow = px.allow_of(t, pap); ok = pap & (t < 64); v = np.asarray(P.sv[w]).astype(np.float32) if not M else made((17, 1024, 1024), np.random.default_rng([a.world, w]), pap); iqr = float(np.subtract(*np.percentile(v[:, ::8, ::8][:, pap[::8, ::8]], [75, 25])))
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            left['letters'] += 1; d = P.pos(np.random.default_rng([8101, 0, j]), comp=j, r=cg5.R_APPLY, mode='own')
            if d is None: left['no crop'] += 1; continue
            K = d['K'].astype(bool); at = (int(d['y0']), int(d['x0'])); sd = AS.sdist(K); core = sd <= -3
            if core.sum() < 60: left['core under 60 px'] += 1; continue
            cut = lambda X, q: X[..., q[0]:q[0] + 160, q[1]:q[1] + 160]; kp = float(cut(pap, at)[K].mean()); SP = dict(MATCHED=AS.spots(P, w, K, sd, kp, np.random.default_rng([8102, 0, j]), 1500), NEAR=D.near(K, at, allow, np.random.default_rng([8103, 0, j]))); wl = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.); u = cut(v, at).copy()
            if M and a.made: u = moved(u, a.made, wl)
            if M and a.plant == 'face': c_ = height(smooth(u)); zz = np.arange(17.)[:, None, None]; u = u + (.1 * iqr * np.exp(-.5 * ((zz - (c_ - 2.5)) / 1.) ** 2) * wl).astype(np.float32)
            elif M and a.plant: hh = np.clip(height(smooth(u)), 0, 16); hh = (hh - hh[core].mean()) * (a.plant == 'locked'); zz = np.arange(17.)[:, None, None]; u = u + (.3 * iqr * np.exp(-.5 * ((zz - 7 - hh) / 2.) ** 2) * wl).astype(np.float32)
            XT = {}
            for k, S in SP.items():
                if len(S) > 1: x = cut(v, S[0]).copy(); XT[k] = dict(UP=moved(x, .25, wl), DOWN=moved(x, -.25, wl), BLUR=x + (ndi.convolve1d(x, [.25, .5, .25], axis=0, mode='nearest') - x) * wl, FLAT=x + .068 * iqr * wl)
            for sg in SIG:
                one = lambda x, q: (lambda E: (None, None) if E is None else (fit(x, E, core, iqr), E))(expected(x, K, sd, cut(ok, q), sg)); f0, E0 = one(u, at); lf = LEFT[sg]
                if f0 is None: lf['letter: no flanks or a gap' if E0 is None else 'letter: no depth slope'] += 1; continue
                e = dict(scroll=sc, comp=comp[n], bin=str(d['st']), fit=f0.tolist()); prof = lambda x, E: ((x - E)[:, core].mean(1) / iqr); bare = []
                for k, S in SP.items():
                    q = [(s, *one(cut(v, s).copy(), s)) for s in S]; lf[f'{k} spots'] += len(q); q = [z for z in q if z[1] is not None]; lf[f'{k} spots kept'] += len(q)
                    if not q: break
                    e[k] = np.mean([z[1] for z in q], 0).tolist(); first = q[0] if k == 'MATCHED' else first; bare += [prof(cut(v, z[0]), z[2]) for z in q]
                    if len(q) > 1:
                        y = np.array([z[1][2] for z in q]); SPREAD[sg] += (y - y.mean()).tolist()
                        if q[0][0] == S[0]: rest = np.mean([z[1] for z in q[1:]], 0); e['C ' + k] = {nm: (z - rest).tolist() for nm, z in [('SHAM', q[0][1])] + [(nm, one(x, S[0])[0]) for nm, x in XT[k].items()] if z is not None}
                if 'NEAR' not in e or 'MATCHED' not in e: lf['no bare spot left'] += 1; continue
                h = height(E0)
                if not (M and a.follows): VS[sg].append(e); continue
                s1, _, E1 = first; x1 = cut(v, s1); h1 = height(E1)[core]; ht = height(smooth(x1))[core]; mid = lambda q: q - q.mean(); g0 = (np.gradient(E0, axis=0)[:, core] / iqr * mid(h[core])); g1 = (np.gradient(E1, axis=0)[:, core] / iqr * mid(h1)); RS[sg].append((len(VS[sg]), ((u - E0)[:, core] / iqr).astype(np.float32), mid(h[core]), prof(u, E0) - np.mean(bare, 0), ((x1 - E1)[:, core] / iqr).astype(np.float32), mid(h1), mid(ht), float(h[core].mean()), prof(u, E0), float(h1.mean()), prof(x1, E1), g0.astype(np.float32), g1.astype(np.float32))); VS[sg].append(e)
    if a.shard: json.dump(dict(VS=VS, SPREAD=SPREAD, LEFT=LEFT, left=left, shard=a.shard, code=md5(os.path.abspath(__file__))), open(a.out, 'w'), default=float); print('shard', a.shard, {s: len(q) for s, q in VS.items()}); return
    if a.merge:
        for s_ in S_:
            [left.__setitem__(k, left[k] + q) for k, q in s_['left'].items()]
            for s in SIG: VS[s] += s_['VS'][str(s)]; SPREAD[s] += s_['SPREAD'][str(s)]; [LEFT[s].__setitem__(k, LEFT[s][k] + q) for k, q in s_['LEFT'][str(s)].items()]
    sp = {s: float(1.4826 * np.median(np.abs(SPREAD[s]))) for s in SIG}; nl = {s: sum(e['scroll'] == 'PHerc0814' for e in VS[s]) for s in SIG}; sg = min(sp, key=lambda s: sp[s] / max(nl[s], 1) ** .5); V, R = VS[sg], RS[sg]; left.update(LEFT[sg]); print('flank width picked on bare spots only:', sg, 'px | spread of SHIFT between bare spots of one letter, layers:', {k: round(q, 3) for k, q in sp.items()}, '| 0814 letters each can serve:', nl)
    print(f"{f'INVENTED PAPYRUS, letters moved by {a.made}, MEANS NOTHING. ' if M else ''}STEP 1b: {len(V)} letters used of {left['letters']};", {k: q for k, q in left.items() if k != 'letters'}); O = {}; F = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
    for sc in ('PHerc0814', 'PHerc0139', 'PHerc0500P2'):
        I = [i for i, e in enumerate(V) if e['scroll'] == sc]; E = [V[i] for i in I]; g = [e['comp'] for e in E]
        if len(set(g)) < 2: print(sc, 'under 2 places'); continue
        print(f"{sc}{' DECIDES' if sc == 'PHerc0814' else ' (beside)'}: {len(E)} letters, {len(set(g))} places, 98.75 % ends"); L = {(k, b): lin([e['fit'][i] - e[k][i] for e in E], g) for i, b in enumerate(N) for k in ('MATCHED', 'NEAR')}; C = {}; bad = []
        for k in ('MATCHED', 'NEAR'):
            q = [e for e in E if 'C ' + k in e and len(e['C ' + k]) == 5]; gg = [e['comp'] for e in q]; C[k] = {m: lin([e['C ' + k][m][2] for e in q], gg, .99375 if m == 'SHAM' else .9875) for m in ('SHAM', 'UP', 'DOWN', 'BLUR', 'FLAT')}; s0 = C[k]['SHAM'][0]; dl = {m: C[k][m][0] - s0 for m in C[k]}; tests = dict(SHAM=C[k]['SHAM'][1] <= 0 <= C[k]['SHAM'][2], UP=.15 <= dl['UP'] <= .35, DOWN=-.35 <= dl['DOWN'] <= -.15, BLUR=abs(dl['BLUR']) <= .05, FLAT=abs(dl['FLAT']) <= .05); bad += [f'{m} {k}' for m, z in tests.items() if not z]; print(f'   control {k}: sham {F(C[k]["SHAM"])} | difference to it: ' + ', '.join(f'{m} {dl[m]:+.3f}' for m in ('UP', 'DOWN', 'BLUR', 'FLAT')))
        m, n_ = L['MATCHED', 'SHIFT'], L['NEAR', 'SHIFT']; w_ = 'TOO FEW PLACES' if m[4] < 6 else f'NO WORD, CONTROL FAILED: {bad}' if bad else 'NO SHIFT' if max(abs(m[1]), abs(m[2])) <= .1 else 'SHIFTED' if m[1] * m[2] > 0 and n_[1] * n_[2] > 0 and m[0] * n_[0] > 0 and min(abs(m[0]), abs(n_[0])) >= .05 else 'NOT SHOWN'
        lo_, up_ = L['MATCHED', 'LOWER FACE'], L['MATCHED', 'UPPER FACE']; side = lambda q: 0 if q[1] * q[2] <= 0 else np.sign(q[0])
        if w_ == 'SHIFTED': w_ = 'SHIFTED: RELIEF (both faces alike)' if side(lo_) == side(up_) != 0 else 'SHIFTED: INK ON ONE FACE, not relief' if (side(lo_) != 0) != (side(up_) != 0) else 'SHIFTED: FACES DISAGREE, no reading as relief'
        for b in N: print(f"   {b:6s} MATCHED {F(L['MATCHED', b])} | NEAR {F(L['NEAR', b])}" + (f'  -> {w_}' if b == 'SHIFT' else '  (report-only)'))
        if not R: O[sc] = dict(word=w_, lines={f'{k} {b}': z for (k, b), z in L.items()}, controls=C, bad=bad, follows='NOT COMPUTED: version 1 failed its rehearsal'); continue
        sub = [R[i] for i in I]; pl = np.array(g); KN = ('letter', 'bare', 'one depth', 'bright', 'locked', 'upside down'); A_, B_ = {k: np.zeros((len(sub), 2)) for k in KN}, {k: np.zeros((len(sub), 2, 2)) for k in KN}; P4 = {y: np.mean([s[3] for s, q in zip(sub, pl) if q != y], 0) for y in set(g)}; er = np.array([((s[5] - s[6]).std(), s[6].std(), (s[5] * s[6]).sum(), (s[6] ** 2).sum()) for s in sub])
        for x, s in enumerate(sub):
            T = P4[pl[x]]; one_ = np.repeat(T[:, None], len(s[5]), 1)
            for k, r, h, gh in (('letter', s[1], s[2], s[11]), ('bare', s[4], s[5], s[12]), ('one depth', s[4] + one_, s[5], s[12]), ('bright', s[4] + 3 * one_, s[5], s[12]), ('locked', s[4] + lock(T, s[6]), s[5], s[12]), ('upside down', s[4] + lock(T, -s[6]), s[5], s[12])): c = lambda a: (a - a.mean(1, keepdims=True)).ravel(); X = np.stack([c(lock(T, h)), c(gh)], 1); A_[k][x], B_[k][x] = X.T @ c(r), X.T @ X
        ids = np.unique(pl); sl = lambda k, w: float(np.linalg.solve(B_[k][w].sum(0), A_[k][w].sum(0))[0]); cal = lambda w: (sl('letter', w) - sl('bare', w)) / (sl('locked', w) - sl('bare', w)); al = np.arange(len(sub)); dr = [np.concatenate([np.flatnonzero(pl == y) for y in np.random.default_rng([91, b]).choice(ids, len(ids))]) for b in range(1000)]; rg = lambda fn: [float(fn(al)), *(float(q) for q in np.percentile([fn(w) for w in dr], [2.5, 97.5]))]; lam = {k: rg(lambda w, k=k: sl(k, w)) for k in KN}; df = {k: rg(lambda w, k=k: sl(k, w) - sl('bare', w)) for k in KN[2:]}; lam['CAL'] = c_ = rg(cal); ok_ = df['locked'][1] > 0 and df['upside down'][2] < 0 and abs(df['bright'][0]) <= .1; fw = 'TOO FEW PLACES' if len(ids) < 6 else 'NO WORD, YARDSTICK FAILED' if not ok_ else 'FOLLOWS THE SURFACE' if c_[1] > .5 else 'ONE DEPTH' if -.2 < c_[1] and c_[2] < .2 else 'INCONCLUSIVE'
        rel = np.arange(-7., 8.); z = np.arange(17.); al_ = lambda a, b: np.nanmean([np.interp(rel + s[a], z, s[b], np.nan, np.nan) for s in sub], 0); pf = (al_(7, 8) - al_(9, 10)).round(3).tolist()
        print('   SURFACE, 95 %: slope ' + ' | '.join(f'{k} {F(lam[k])}' for k in KN) + f"\n   minus bare: {' | '.join(f'{k} {F(df[k])}' for k in KN[2:])}\n   CAL {F(c_)} -> {fw} (report-only) | expected height on bare spots: error {np.median(er[:, 0]):.2f} layers, true spread {np.median(er[:, 1]):.2f}, slope on the true height {er[:, 2].sum() / er[:, 3].sum():.2f}\n   ink minus bare by layers from the expected height (-7 to 7), IQR: {pf}"); O[sc] = dict(word=w_, lines={f'{k} {b}': z for (k, b), z in L.items()}, controls=C, bad=bad, follows=lam, follows_word=fw, minus_bare=df, profile=pf)
    json.dump(dict(lines=O, letters=V, left=left, made=a.made, plant=a.plant, sigma=sg, code=md5(os.path.abspath(__file__)), step1=md5(D.__file__)), open(a.out, 'w'))
if __name__ == '__main__': main()
