"""STEP 1: DOES REAL INK CHANGE THE PAPYRUS' OWN DETAIL UNDER THE STROKE? (PF0_DETAIL.md, the test rules ea15e68e) CT values of SPLIT3's fold 0 letters, NO READER. Any paint built from it is for 1A / 1B readers only.
LETTERS: every letter P.pos accepts (seed [8101, fold, letter], as away_spots.py) in the 112 windows of fold 0 that TINY_SHARES.json keeps; 0814 decides, 0139 and 00P2 beside. CORE = 3 px or more inside the outline K, at least 60 px.
BARE SPOTS for the same outline, same window: MATCHED = away_spots.spots, the donor rule of away_pairs2 (seed [8102, fold, letter], 1500 tries, up to 8) | NEAR = outline wholly on px.allow_of papyrus, its gap to the letter 8 to 64 px, up to 6 drawn. A letter needs one or more of both.
BANDS (Gaussian, half power at 6.3 and 25 px: local, nothing far away leaks in): FINE under 6.3 px, MIDDLE 6.3 to 25. In each spot and layer a flat letter of the outline (1 px blur) is fitted to the band in the core and taken off, for letters and bare spots alike: a plain brightness step is not detail.
RATIO of a letter = exp(ln rms in its core - mean ln rms over its bare spots). DECIDES: layers 5 to 11 of 0..16 (chosen from our paint's depth profile); all, top 5 and bottom 5 report-only. Places weigh sqrt(letters), place redraws and t as proof3d.est, 98.75 % ends.
WORDS ((110) 1b): CHANGES = MATCHED wholly outside 1.00 +- .02 AND NEAR without 1.00 on the same side | NOTHING TO COPY = MATCHED within 1.00 +- .02 | NOT SHOWN. Under 6 places: TOO FEW.
CONTROLS on bare spots, where the truth is known: SHAM one spot against the others, both kinds, must take in 1.00 | FLAT the sham spot plus a flat letter of .068 IQR, must take in 1.00 | DAMPED the sham spots with all their own detail under 25 px weakened by 10 % under the outline, must say CHANGES. Beside: the letters themselves damped by 10 % ((110) 1c's wording).
"""
import argparse, hashlib, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away_spots as AS, train3d as T3; from scipy import fft, stats; from collections import defaultdict
cg5 = AS.cg5; G1, G2 = .1325 * 6.3, .1325 * 25; B = ('FINE', 'MIDDLE'); LAY = dict(decides=slice(5, 12), all=slice(0, 17), top=slice(0, 5), bottom=slice(12, 17)); PINS = dict(filed='ea15e68e08e9731ff9f1af988caf5f4f', split='9a50c243ad3e181ed336c78768dbcb63', shares='280221dd')
def stop(x): sys.exit('REFUSED: ' + x)
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def bands(v): g = [cv2.GaussianBlur(x, (0, 0), G1) for x in v]; return dict(FINE=np.stack([x - y for x, y in zip(v, g)]), MIDDLE=np.stack([y - cv2.GaussianBlur(x, (0, 0), G2) for x, y in zip(v, g)]))
def ln_rms(b, w, core):
    x = b[:, core]; w = w[core]; x = x - x.mean(1, keepdims=True); w = w - w.mean(); e = x - (x @ w / max(w @ w, 1e-12))[:, None] * w; p = (e ** 2).mean(1); return np.array([np.log(p[s].mean()) / 2 for s in LAY.values()])
def near(K, at, allow, rng, cap=6):
    """corners of the same 160 crop, moved, so that K lies on bare papyrus with a gap of 8 to 64 px to itself at home"""
    y0, x0 = at; r = 160; ya, xa = max(0, y0 - r), max(0, x0 - r); yb, xb = min(allow.shape[0], y0 + 160 + r), min(allow.shape[1], x0 + 160 + r); m = np.ones((yb - ya, xb - xa), np.uint8); m[y0 - ya:y0 - ya + 160, x0 - xa:x0 - xa + 160] = ~K; d = cv2.distanceTransform(m, cv2.DIST_L2, 5); sh = (m.shape[0] + 160, m.shape[1] + 160); F = np.conj(fft.rfft2(K.astype(np.float32), sh)); hit = lambda q: np.rint(fft.irfft2(fft.rfft2(q.astype(np.float32), sh) * F, sh)[:m.shape[0] - 159, :m.shape[1] - 159]); C = np.argwhere((hit(~allow[ya:yb, xa:xb] | (d < 8)) == 0) & (hit(d <= 64) > 0)); return [(int(C[k][0] + ya), int(C[k][1] + xa)) for k in rng.permutation(len(C))[:cap]]
def est(x, g, lv=.9875):
    """proof3d.est without seeds: value, ends, effective places, places"""
    x = np.asarray(x, float); g = np.unique(g, return_inverse=True)[1]; n = np.bincount(g); m = np.bincount(g, x) / n; w = np.sqrt(n); co = w / w.sum(); me = 1 / (co ** 2).sum(); q = np.random.default_rng(59).multinomial(len(n), np.full(len(n), 1 / len(n)), 4000).astype(float); vp = ((q @ (w * m)) / (q @ w)).var() * me / (me - 1) if me > 1 else np.nan; h = stats.t.ppf(lv, me - 1) * vp ** .5 if me > 1 else np.nan; v = float(co @ m); return [float(np.exp(z)) for z in (v, v - h, v + h)] + [float(me), len(n)]
def word(m, n): return 'TOO FEW PLACES' if m[4] < 6 else 'NOTHING TO COPY' if m[1] >= .98 and m[2] <= 1.02 else 'CHANGES' if (m[1] > 1.02 and n[1] > 1) or (m[2] < .98 and n[2] < 1) else 'NOT SHOWN'
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'out')]; p.add_argument('--test rules', default=''); p.add_argument('--noise', type=int, default=0); a = p.parse_args(); os.path.exists(a.out) and stop('read once already'); md5(a.split) == PINS['split'] and md5(a.shares).startswith(PINS['shares']) or stop('another split or list'); a.noise or os.path.exists(a.filed) and md5(a.filed) == PINS['test rules'] or stop('no the test rules'); px = T3.A.frozen()[1]; cv2.setNumThreads(2); SH = json.load(open(a.shares)); keep = [n for n in SH['rows'] if n not in SH['dropped']]; c = json.load(open(a.split))['cells']; f0 = set(c['0A']['train']) | set(c['0A']['test']); len(keep) == 112 and set(keep) <= f0 and not set(keep) & (set(c['1A']['train']) | set(c['1B']['train'])) or stop('not the 112 windows of fold 0')
    comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; P = cg5.Pack(a.pack, 0, 'train'); set(keep) <= set(P.names) or stop('windows missing from the pack'); W = [w for w, n in enumerate(P.names) if n in keep]; W = sorted(W, key=lambda w: P.w[w]['sample'] != 'PHerc0814')[:a.noise] if a.noise else W; V = []; left = defaultdict(int)
    for w in W:
        n = P.names[w]; sc = P.w[w]['sample']; pap = np.asarray(P.pap[w]).astype(bool); allow = px.allow_of(P.t[w], pap); v = np.asarray(P.sv[w]).astype(np.float32)
        if a.noise: g = np.random.default_rng([5, w]); v = np.stack([cv2.GaussianBlur(g.normal(0, 60, v.shape[1:]).astype(np.float32), (0, 0), 1.2) for _ in v]) + 120
        iqr = float(np.subtract(*np.percentile(v[:, ::8, ::8][:, pap[::8, ::8]], [75, 25]))); bd = bands(v)
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            left['letters'] += 1; d = P.pos(np.random.default_rng([8101, 0, j]), comp=j, r=cg5.R_APPLY, mode='own')
            if d is None: left['no crop'] += 1; continue
            K = d['K'].astype(bool); at = (int(d['y0']), int(d['x0'])); sd = AS.sdist(K); core = sd <= -3
            if core.sum() < 60: left['core under 60 px'] += 1; continue
            kp = float(pap[at[0]:at[0] + 160, at[1]:at[1] + 160][K].mean()); SP = dict(MATCHED=AS.spots(P, w, K, sd, kp, np.random.default_rng([8102, 0, j]), 1500), NEAR=near(K, at, allow, np.random.default_rng([8103, 0, j])))
            if not all(SP.values()): left['no matched spot' if not SP['MATCHED'] else 'no near spot'] += 1; continue
            wl = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.); bw = {b: z[0] for b, z in bands(wl[None]).items()}; cut = lambda X, q: X[:, q[0]:q[0] + 160, q[1]:q[1] + 160]; e = dict(scroll=sc, comp=comp[n], bin=str(d['st']), spots={k: len(s) for k, s in SP.items()})
            def damp(q, b): return float((ln_rms(bands(cut(v, q) - .1 * (cut(bd['FINE'], q) + cut(bd['MIDDLE'], q)) * wl)[b], bw[b], core) - ln_rms(bands(cut(v, q).copy())[b], bw[b], core))[0])
            for b in B:
                o = ln_rms(cut(bd[b], at), bw[b], core); da = damp(at, b)
                for k, s in SP.items():
                    r = np.stack([ln_rms(cut(bd[b], q), bw[b], core) for q in s]); e[f'{k} {b}'] = (o - r.mean(0)).tolist(); e[f'LETTER DAMPED {k} {b}'] = float(o[0] - r.mean(0)[0] + da)
                    if len(s) > 1: x = float(r[0, 0] - r[1:, 0].mean()); fl = float((ln_rms(bands(cut(v, s[0]) + .068 * iqr * wl)[b], bw[b], core) - ln_rms(bands(cut(v, s[0]).copy())[b], bw[b], core))[0]); e[f'SHAM {k} {b}'] = x; e[f'FLAT {k} {b}'] = x + fl; e[f'DAMPED {k} {b}'] = x + damp(s[0], b)
            z = dict(core=sd <= -3, edge=np.abs(sd) < 3, halo=(sd >= 3) & (sd <= 8)); e['zones'] = {k: float((cut(v, at)[5:12][:, m].mean() - np.mean([cut(v, q)[5:12][:, m].mean() for q in SP['MATCHED']])) / iqr) for k, m in z.items()}; V.append(e)
    O = {}; print(f"{'NOISE, MEANS NOTHING. ' if a.noise else ''}STEP 1, {len(W)} windows: {len(V)} letters used of {left['letters']}; left out:", {k: q for k, q in left.items() if k != 'letters'}); F = lambda r: f'{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]'
    for sc in ('PHerc0814', 'PHerc0139', 'PHerc0500P2'):
        E = [e for e in V if e['scroll'] == sc]
        if len({e['comp'] for e in E}) < 2: print(sc, 'under 2 places'); continue
        def line(k, i=None, Q=None): q = [e for e in (Q or E) if k in e]; return est([e[k] if i is None else e[k][i] for e in q], [e['comp'] for e in q])
        print(f"{sc}{' DECIDES' if sc == 'PHerc0814' else ' (beside)'}: {len(E)} letters, {len({e['comp'] for e in E})} places; ratio to bare papyrus, 98.75 % ends")
        for b in B:
            r = {k: line(f'{k} {b}', 0) for k in ('MATCHED', 'NEAR')}; c = {q: {k: line(f'{q} {k} {b}') for k in ('MATCHED', 'NEAR')} for q in ('SHAM', 'FLAT', 'DAMPED', 'LETTER DAMPED')}; bad = [f'{q} {k}' for q in ('SHAM', 'FLAT') for k in c[q] if not c[q][k][1] <= 1 <= c[q][k][2]] + ['DAMPED'] * (word(c['DAMPED']['MATCHED'], c['DAMPED']['NEAR']) != 'CHANGES'); w_ = word(r['MATCHED'], r['NEAR']); w_ = w_ if w_ == 'TOO FEW PLACES' or not bad else f'NO WORD, CONTROL FAILED: {bad}'; O[f'{sc} {b}'] = dict(lines=r, controls=c, word=w_); print(f"  {b:6s} MATCHED {F(r['MATCHED'])} | NEAR {F(r['NEAR'])} -> {w_}"); [print(f"         control {q}: MATCHED {F(c[q]['MATCHED'])} | NEAR {F(c[q]['NEAR'])}{'' if q != 'LETTER DAMPED' else '  ' + word(c[q]['MATCHED'], c[q]['NEAR']) + ' (beside)'}") for q in c]
            print('         report-only, MATCHED by layers:', ', '.join(f"{k} {F(line(f'MATCHED {b}', i))}" for i, k in enumerate(LAY) if i), '| by strength:', ', '.join(f"{s} {F(line(f'MATCHED {b}', 0, [e for e in E if e['bin'] == s]))}" for s in sorted({e['bin'] for e in E}) if len({e['comp'] for e in E if e['bin'] == s}) > 2))
        print('  report-only, brightness against matched spots, layers 5 to 11, papyrus IQR:', ', '.join(f"{k} {np.log(est([e['zones'][k] for e in E], [e['comp'] for e in E])[0]):+.3f}" for k in ('core', 'edge', 'halo')))
    json.dump(dict(lines=O, letters=V, left=left, noise=a.noise, code=md5(os.path.abspath(__file__))), open(a.out, 'w'))
if __name__ == '__main__': main()
