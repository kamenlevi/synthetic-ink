"""THE PRACTICE MIX RUN'S READING, with arms 2-4 (PF0_MIX.md 5d7332ea, PF0_ARMS.md; the test rules, (114) 3b23fa1a, (118) a9fbc4d3). Report-only, never a selection, never one of (112)'s three looks. ONE reading of all arms after the last run.
  seal  ROOT[,ROOT..] OUT.json          every weight T3__{MB,MX,MS,MH,MF}__0B__s{511..514} against its own record (net HS, cell 0B, steps equal, not dry, train3mix 30d2c4e5 / train3arms 1247833c); written once. Arms with no weights are named as missing.
  read  PACK SPLIT3 SHARES ROOT[,ROOT..] SEAL.json OUT --test rules F --test rules-md5 M --device D [--go F] [--dry]
LETTERS ((114) 1, (105), (106)): fold 0's faint letters in cell 0B's TEST windows (SPLIT3 cells['0B']['test']) minus (107)'s dropped windows (SHARES 'dropped'); refused unless the test rules file has md5 M, M is (114)'s, and it names fold 0's faint letters. A letter = a label component's px on the papyrus mask, 100 px or more, median teacher value in the faint bin (px.CUTS), under 1 % empty px (value 0, layers 0-16). A window or place of cell 0B's training is refused (106).
NEAR (the matched bare sites): the same outline moved inside the same window so that it lies 8 to 64 px from the letter; all papyrus; no label and teacher value under 64 within 8 px of it; under 1 % empty px. Offsets on a 2 px grid, nearest first (ties: dy, dx); up to 3, each 8 px or more from the others. D (bright_proof's donor) = the nearest such site 64 to 160 px away. A letter without a NEAR site, or (line i) without D, is left out and counted.
SCORE = proof3d.score's, on ONE untouched pass: px.infer over the whole window with px.norm_stats; smoothed; ranked against the window's own bare px (px.allow_of); a site's score = mean rank over its outline.
  INTACT = letter - mean of its NEAR sites. b = (mean CT over K at the letter - the same at D) / the window's scale, all layers.
LINES (arm minus reference, paired by letter and seed):
  (i) non-bright letters (b <= 0) INTACT | (ii) all faint letters INTACT | (iii) bare BRIGHTER - DIMMER: of a letter's two nearest NEAR sites, ordered by mean CT under the outline, score(brighter) - score(dimmer), each arm alone and arm - reference.
  (iv), (v) and (iii)'s decoys are NOT in this reading (filed amendment; the painter lab 18 Dec).
STATISTICS: letter value = mean over the seeds of (arm - reference) of the same seed; a place = mean of its letters, weighs sqrt(letters); range = 2.5 and 97.5 percentiles of 4000 redraws of places AND seeds (rng 59). Decides: 0139 and 00P2 pooled. 0814 printed apart, no word.
WORDS: against MB: AHEAD (lower end above 0) / BEHIND (upper end below 0) / NO DIFFERENCE SHOWN; MS, MH, MF against MX the same; MS against MH (arm 2 against its sham), on (i) the non-bright letters ((117) 3): ALIGNMENT SHOWN (lower end above 0) / NOT SHOWN; (ii) printed beside. The half-width stands beside every word.
CONTROLS: (a) MB's own INTACT on all faint letters (decides set) has its lower end above 0, else NO WORD on any line; (b) letter and NEAR swapped by a seeded coin per letter: MX - MB's range must take in 0, else NO WORD."""
import argparse, ast, glob, hashlib, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away_spots as AS, train3d as T3; A, cg5 = T3.A, AS.cg5
ARMS, SEEDS, CELL = ('MB', 'MX', 'MS', 'MH', 'MF'), (511, 512, 513, 514), '0B'; R114 = '3b23fa1a756fcb7c6c845bccd2109e6e'; CODE = {'MB': ('train3mix.py', '30d2c4e5e0f889f5eaf989d466d620f0'), 'MX': ('train3mix.py', '30d2c4e5e0f889f5eaf989d466d620f0')} | {a: ('train3arms.py', '1247833c7d36045d5e80948d8ee57ef9') for a in ('MS', 'MH', 'MF')}
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); DEC = ('PHerc0139', 'PHerc0500P2'); APART = 'PHerc0814'
def stop(m): print('STOP:', m, flush=True); sys.exit(1)
def find(roots, n):
    f = [r for r in roots.split(',') if os.path.exists(f'{r}/{n}.pt')]; len(f) <= 1 or stop(f'{n} in two places'); return f[0] if f else None
def seal(roots, out):
    os.path.exists(out) and stop('a seal exists'); R, one, miss = {}, set(), []
    for arm in ARMS:
        for s in SEEDS:
            n = f'T3__{arm}__{CELL}__s{s}'; r = find(roots, n)
            if r is None: miss.append(n); continue
            J = json.load(open(f'{r}/{n}.json')); c = ast.literal_eval(J['code']) if isinstance(J['code'], str) else J['code']; (J['arm'], J['cell'], J['seed'], J['net']) == (arm, CELL, s, 'HS') and md5(f'{r}/{n}.pt') == J['weights'] and c.get(CODE[arm][0]) == CODE[arm][1] or stop(f'{n}: record, weights or code differ')
            R[n] = J['weights']; one.add(json.dumps([J['split'], J['steps'], J['dry']]))
    len(one) == 1 or stop('runs differ in split, length or dry'); q = json.loads(one.pop()); by = {a: sum(n.split('__')[1] == a for n in R) for a in ARMS}
    by['MB'] == by['MX'] == len(SEEDS) or stop('MB and MX need every seed'); json.dump(dict(arms=by, weights=R, missing=miss, split=q[0], steps=q[1], dry=q[2], when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(R), 'weights; missing', miss, md5(out), 'DRY' if q[2] else '')
def letters(pack, split, shares, dry):
    """[(window, place, scroll, K bool, NEAR [masks], D mask or None, b or nan)], counts"""
    px = A.frozen()[1]; SP = json.load(open(split)); SH = json.load(open(shares)); keep = {n for n in SH['rows'] if n not in SH['dropped']}; tw = sorted(set(SP['cells'][CELL]['test']) & keep); tr = set(SP['cells'][CELL]['train']); set(tw) & tr and stop('a test window is in training')
    comp = {q['win']: q['comp'] for q in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}; trp = {comp[x] for x in tr if x in comp}; P = cg5.Pack(pack, 0, 'train'); L, C = [], dict(windows=0, components=0, small=0, not_faint=0, empty=0, place_in_training=0, no_near=0, no_d=0, used=0)
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
    for w, n in enumerate(P.names):
        if n not in tw: continue
        C['windows'] += 1
        if dry and C['windows'] > 2: break
        v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); vz = (v == 0).mean(0).astype(np.float32); HW = lab.shape
        bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            C['components'] += 1; K = (lab == int(P.comps[j, 1])) & pap
            if K.sum() < 100: C['small'] += 1; continue
            if np.digitize(np.median(t[lab == int(P.comps[j, 1])]), px.CUTS) != 0: C['not_faint'] += 1; continue
            if vz[K].mean() >= .01: C['empty'] += 1; continue
            if comp[n] in trp: C['place_in_training'] += 1; continue
            ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); k = K[y0:ys.max() + 1, x0:xs.max() + 1]; dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            def site(dy, dx):
                a, b = y0 + dy, x0 + dx
                if a < 0 or b < 0 or a + k.shape[0] > HW[0] or b + k.shape[1] > HW[1]: return None
                s = (slice(a, a + k.shape[0]), slice(b, b + k.shape[1])); d = dk[s][k]
                if bad[s][k].any() or vz[s][k].mean() >= .01: return None
                return d.min(), (a, b)
            near, D, used = [], None, [(int(y0), int(x0))]; kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
            def apart(p, q):
                """the outline at p and at q are 8 px or more apart"""
                da, db = q[0] - p[0], q[1] - p[1]; h, w_ = k.shape
                if abs(da) >= h + 8 or abs(db) >= w_ + 8: return True
                o = np.zeros((h + 16 + 2 * abs(da), w_ + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w_ + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w_] = k; return not (o & z).any()
            for dy, dx in OFF:
                q = site(int(dy), int(dx))
                if q is None or q[0] < 8 or not all(apart(u, q[1]) for u in used[1:]): continue
                if q[0] <= 64 and len(near) < 3: near.append(q[1]); used.append(q[1])
                elif 64 < q[0] <= 160 and D is None: D = q[1]; used.append(q[1])
                if len(near) == 3 and D is not None: break
            if not near: C['no_near'] += 1; continue
            st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [n], {})[0]; at = lambda X, p: X[..., p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]][..., k]; b = float((at(v, (y0, x0)).mean() - at(v, D).mean()) / st[1]) if D is not None else np.nan; C['no_d'] += D is None
            br = [float(at(v, p).mean()) for p in near]; L.append(dict(w=w, n=n, place=comp[n], scroll=P.w[w]['sample'], k=k, own=(int(y0), int(x0)), near=near, D=D, b=b, bright=br)); C['used'] += 1
    return P, L, C
def score(a, P, L, Z):
    """{name: [(letter score, mean NEAR score, [NEAR scores])]}"""
    import torch; torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); S = {}; ws = sorted({e['w'] for e in L})
    for n, h in Z['weights'].items():
        r = find(a.roots, n); md5(f'{r}/{n}.pt') == h or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{r}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); t0 = time.time(); S[n] = [None] * len(L)
        for w in ws:
            nm = P.names[w]; st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [nm], {})[0]; sm = px.smooth(px.infer(m, np.asarray(P.sv[w]), st, a.device)); sb = np.sort(sm[px.allow_of(P.t[w], P.pap[w])]); rk = lambda e, p: float(px.rank_in(sb, sm[p[0]:p[0] + e['k'].shape[0], p[1]:p[1] + e['k'].shape[1]][e['k']]).mean())
            for i, e in enumerate(L):
                if e['w'] == w: z = [rk(e, p) for p in e['near']]; S[n][i] = (rk(e, e['own']), float(np.mean(z)), z)
        print(f'read {n}: {len(ws)} windows, {time.time() - t0:.0f} s', flush=True)
    return S
def est(val, place, nb=4000):
    """val: (seeds, letters) arm - reference; value, ends, places"""
    pl, g = np.unique(place, return_inverse=True); rng = np.random.default_rng(59); f = lambda V, wp: (lambda pv: (np.sqrt(np.bincount(g, minlength=len(pl))) * wp * pv).sum() / (np.sqrt(np.bincount(g, minlength=len(pl))) * wp).sum())(np.bincount(g, V, len(pl)) / np.maximum(np.bincount(g, minlength=len(pl)), 1))
    v = f(np.nanmean(val, 0), np.ones(len(pl))); B = [f(np.nanmean(val[rng.integers(0, len(val), len(val))], 0), np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl))) for _ in range(nb)]; lo, hi = np.percentile(B, [2.5, 97.5]); return float(v), float(lo), float(hi), len(pl)
def read(a):
    (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant')
    a.filed_md5 == R114 and md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or stop('(105): no test rules that names these letters'); Z = json.load(open(a.seal)); Z['dry'] and not a.dry and stop('a dry seal'); md5(a.split) == Z['split'] or stop('other split')
    P, L, C = letters(a.pack, a.split, a.shares, a.dry); print('letters:', C, flush=True); S = score(a, P, L, Z); np.savez(a.out + '_scores.npz', S=json.dumps(S), place=[e['place'] for e in L], scroll=[e['scroll'] for e in L], b=[e['b'] for e in L], bright=json.dumps([e['bright'] for e in L]), seal=md5(a.seal), code=md5(os.path.abspath(__file__)))
    if a.dry: print('DRY, MEANS NOTHING: scores saved, no line is computed.'); return
    J, out = lines(L, S, C); J |= dict(seal=md5(a.seal), code=md5(os.path.abspath(__file__)), filed=a.filed_md5); print('\n'.join(out)); json.dump(J, open(a.out + '.json', 'w'), indent=1)
def lines(L, S, C):
    pl, sc, b = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]), np.array([e['b'] for e in L]); arms = [x for x in ARMS if all(f'T3__{x}__{CELL}__s{s}' in S for s in SEEDS)]
    M = lambda x, f: np.array([[f(S[f'T3__{x}__{CELL}__s{s}'][i], i) for i in range(len(L))] for s in SEEDS])
    intact = lambda q, i: q[0] - q[1]; coin = np.random.default_rng(6464).random(len(L)) < .5; shuf = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1])
    def bd(q, i):
        if len(q[2]) < 2: return np.nan
        o = np.argsort(L[i]['bright'][:2])[::-1]; return q[2][o[0]] - q[2][o[1]]
    V = {x: dict(intact=M(x, intact), shuf=M(x, shuf), bd=M(x, bd)) for x in arms}; J = dict(letters=C, arms=arms, lines={}); out = []
    def line(tag, val, sel, word):
        k = sel & np.isfinite(val).all(0)
        if k.sum() == 0 or len(set(pl[k])) < 3: out.append(f'{tag}: too few ({int(k.sum())} letters, {len(set(pl[k]))} places)'); return None
        v, lo, hi, np_ = est(val[:, k], pl[k]); w = word(lo, hi) if word else ''; J['lines'][tag] = dict(value=v, lo=lo, hi=hi, places=np_, letters=int(k.sum()), word=w); out.append(f'{tag}: {v:+.3f} [{lo:+.3f}, {hi:+.3f}] half-width {(hi - lo) / 2:.3f}, {int(k.sum())} letters on {np_} places' + (f'  -> {w}' if w else '')); return lo, hi
    ah = lambda lo, hi: 'AHEAD' if lo > 0 else 'BEHIND' if hi < 0 else 'NO DIFFERENCE SHOWN'; dec = np.isin(sc, DEC); app = sc == APART
    ca = line('CONTROL (a) MB alone, INTACT, all faint letters', V['MB']['intact'], dec, None); cb = line('CONTROL (b) MX - MB, letter and NEAR swapped by a coin', V['MX']['shuf'] - V['MB']['shuf'], dec, None)
    ok = ca is not None and ca[0] > 0 and cb is not None and cb[0] <= 0 <= cb[1]; out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD ON ANY LINE')); wd = (lambda f: f) if ok else (lambda f: None)
    for x in arms:
        out.append(f'{x} alone: INTACT all faint'); line(f'{x} alone INTACT (ii)', V[x]['intact'], dec, None); line(f'{x} alone BRIGHTER - DIMMER (iii)', V[x]['bd'], dec, None)
    for x, ref in [(x, 'MB') for x in arms if x != 'MB'] + [(x, 'MX') for x in ('MS', 'MH', 'MF') if x in arms]:
        d = {k: V[x][k] - V[ref][k] for k in ('intact', 'bd')}; line(f'{x} - {ref} (i) non-bright letters', d['intact'], dec & (b <= 0), wd(ah)); line(f'{x} - {ref} (ii) all faint letters', d['intact'], dec, wd(ah)); line(f'{x} - {ref} (iii) bare brighter - dimmer', d['bd'], dec, None)
        line(f'{x} - {ref} 0814 apart, (ii), no word', d['intact'], app, None)
    if 'MS' in arms and 'MH' in arms: line('MS - MH (arm 2 against its sham) (i) non-bright letters', V['MS']['intact'] - V['MH']['intact'], dec & (b <= 0), wd(lambda lo, hi: 'ALIGNMENT SHOWN' if lo > 0 else 'ALIGNMENT NOT SHOWN')); line('MS - MH (ii) all faint letters, beside', V['MS']['intact'] - V['MH']['intact'], dec, None)
    return J, out
if __name__ == '__main__':
    if sys.argv[1] == 'seal': seal(*sys.argv[2:4]); sys.exit()
    p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); read(p.parse_args())
