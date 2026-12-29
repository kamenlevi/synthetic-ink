"""
  dial.py calib OUT.json     offsets, centres and laws from spent / training rows
  dial.py ring CALIB.json    integrity and ring (d) at every integer shift of both laws, CPU
  dial.py shape CALIB.json T0_22 T1_22 T1_12    corr, distance, DEPTH with the law applied (T per model and number of components, from the rule run the judge names). ONLY after the checker has checked that run
k > 0 moves the ink deeper (towards layer 16). Vacated layers get 0, what leaves the 17 layers is dropped."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, json, hashlib, types; import numpy as np
S = 'LABS/first_painters/'; RUN = 'DISK/prizes_renders/the painter lab/cgen5_deltaw/run'; D5D = 'DISK/prizes_renders/the painter lab/cgen5_delta/run'; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); PICK = {0: 'w 1', 1: 'w 2.5'}; FILL = 1.75
def mv(d, k):
    """integer shift along axis 0, zeros in the vacated layers"""
    o = np.zeros_like(d); n = len(d)
    if k == 0: return d.copy()
    if abs(k) < n: o[max(k, 0):n + min(k, 0)] = d[max(-k, 0):n - max(k, 0)]
    return o
def law(c, a, rg, n): return np.floor(c + rg.uniform(-a, a, n) + rg.random(n)).astype(int)   # stochastic rounding: mean c, range floor(c - a) .. ceil(c + a)
def ref():
    p = f'{S}/code/cgen4/shapepower.py'; t = open(p).read(); assert hashlib.md5(t.encode()).hexdigest() == '442a65e6e549f0118523000e4387c71c'; d = {'__name__': 'sp'}; exec(t[:t.index('\nG = {}')].replace('__file__', repr(p)).replace('print(', '(lambda *a, **k: None)('), d); return types.SimpleNamespace(**d)
def refof(sp, sc):
    R, s, r = sp.R, np.char.count(sp.R['win'].astype(str), {'PHerc0139': '0139', 'PHerc0814': '0814', 'PHerc0500P2': '00P2'}[sc]) > 0, sp.R['kind'] == 'real'; D = []
    for q in np.unique(R['place'][s & r]):
        a = s & r & (R['place'] == q); b = s & ~r & np.isin(R['win'], R['win'][a])
        if b.any(): D.append(R['prof'][a].astype(float).mean(0) - R['prof'][b].astype(float).mean(0))
    return np.array(D)
def rows(Z, f, sc, name='w 1'):
    k = (Z['setting'] == name) & (Z['fold'] == f) & (Z['scroll'] == sc) & (Z['st'] != 'faint'); u = np.unique(Z['comp'][k]); return np.array([Z['prof'][k & (Z['comp'] == c)].mean(0) for c in u]), u, sorted(set(Z['win'][k].tolist()))
def bs(sp, C, D, n, rg):
    f = lambda A: np.vstack([np.ones(len(A)) / len(A), rg.multinomial(len(A), np.full(len(A), 1 / len(A)), n) / len(A)]) @ A; p, q = f(C), f(D); return p, q, np.concatenate([sp.offset(p[i:i + 1000], q[i:i + 1000]) for i in range(0, n + 1, 1000)])
def centre(o): lo, hi = np.percentile(o[1:], [2.5, 97.5]); return float(-o[0]), float(max(FILL, hi - o[0], o[0] - lo)), float(lo), float(hi)
if __name__ == '__main__':
    mode = sys.argv[1]; print('dial.py', m5(__file__), mode, flush=True); Z = np.load(f'{RUN}/PROFILES.npz'); sp = ref(); assert sp.offset(mv(sp.REF, 2)[None], sp.REF[None])[0] > 0 > sp.offset(mv(sp.REF, -2)[None], sp.REF[None])[0], 'sign'
if __name__ == '__main__' and mode == 'calib':
    J = dict(code=m5(__file__), profiles=m5(f'{RUN}/PROFILES.npz'), law='k = floor(c + U(-a, a) + U(0, 1)), seed [3203, model, component]', cells={}); rg = np.random.default_rng(3200)
    for sc in ('PHerc0139', 'PHerc0500P2', 'PHerc0814'):
        D = refof(sp, sc); _, _, o = bs(sp, np.repeat(D.mean(0)[None], 2, 0), D, 10000, rg); r = np.percentile(o[1:], [2.5, 97.5]); print(f'{sc}: {len(D)} real places, the reference against its own redraws: offset 95 % [{r[0]:+.2f}, {r[1]:+.2f}]')
        for f in (1, 0):
            C, u, w = rows(Z, f, sc)
            if len(C) < 2: print(f'  model {f}: {len(C)} components -> c = 0, report-only'); c = dict(c=0., a=None, use=False, n=len(C))
            else:
                _, _, o = bs(sp, C, D, 10000, rg); cc, a, lo, hi = centre(o); use = sc != 'PHerc0814' and len(C) >= 10 and r[1] - r[0] <= 5; c = dict(c=cc if use else 0., a=a if use else None, offset=float(o[0]), ci=[lo, hi], n=len(C), use=bool(use)); print(f'  model {f}: {len(C)} components, {len(w)} windows, offset {o[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]' + (f' -> centre c {cc:+.2f}, half-width a {a:.2f}, integer shifts {int(np.floor(cc - a))} .. {int(np.ceil(cc + a))}' if use else ' -> c = 0, report-only'))
            c['windows'] = w; c['windows_md5'] = hashlib.md5('\n'.join(w).encode()).hexdigest(); J['cells'][f'{f} {sc}'] = c
    for f in (0, 1):
        for k, c in J['cells'].items():
            if k[0] == str(f) and not c['use']: c['a'] = J['cells'][f'{f} PHerc0139']['a']
    json.dump(J, open(sys.argv[2], 'w'), indent=1); print('wrote', sys.argv[2], m5(sys.argv[2]))
if __name__ == '__main__' and mode == 'ring':
    J = json.load(open(sys.argv[2])); sys.path.insert(0, f'{S}/code/cgen4'); t = open(f'{S}/code/cgen4/deltaw.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('74641522'); a = '    # ------------------------------------------------------------ run\n'; assert t.count(a) == 1; t = t[:t.index(a)] + '    return locals()\n'; w = types.ModuleType('dw'); w.__file__ = f'{S}/code/cgen4/deltaw.py'; sys.argv = [w.__file__, RUN, D5D, '--report', 'inner']; exec(compile(t, w.__file__, 'exec'), w.__dict__); L = w.main(); d, cg5 = L['d'], L['cg5']; RG = L['RG']; fails = {}
    for f in (1, 0):
        cs = [c for k, c in J['cells'].items() if k[0] == str(f)]; ks = range(int(min(np.floor(c['c'] - c['a']) for c in cs)), int(max(np.ceil(c['c'] + c['a']) for c in cs)) + 1)
        for part in ('inner', 'train'):
            I = L['letters'](f, part); names = ['w 2.5'] + ([PICK[f]] if PICK[f] != 'w 2.5' else []); [L['paint'](I, n) for n in names]; g = np.array([q['g'] for q in I]); W = w.draws(g)[:1001]
            for q in I: q['Fb'] = d.FF(q['b'], q['M']); q['sb'] = L['stats'](q['b']['x'], q, q['Fb'])
            y = np.array([q['sb'][1] for q in I])
            for n in names:
                for k in ks:
                    v, clip = [], []
                    for q in I:
                        B, M = q['b']['x'], q['M']; D = q['ink'][n].astype(float) - q['zero']['final']; E = mv(D, k); X = B.copy(); X[:, M] = np.clip(np.rint(B[:, M] + E), 0, 255).astype(np.uint8)
                        assert np.isfinite(D).all() and np.array_equal(X[:, ~M], B[:, ~M]); e = np.zeros(17, bool); e[max(k, 0):17 + min(k, 0)] = True; assert np.array_equal(X[~e], B[~e]), 'vacated layers'
                        if k == 0: assert np.array_equal(X, L['crop'](q, n)), 'k = 0 is not the saved crop'
                        else: assert np.array_equal(E[e], D[np.roll(e, -k)]), 'more than a shift'
                        v.append(L['stats'](X, q, q['Fb'])[1]); z = B[:, M] + E; clip.append(((z < -.5) | (z > 255.5)).mean())
                    v = np.array(v); r = np.exp(W @ (np.log(v + 1e-6) - np.log(y + 1e-6)) / W.sum(1, keepdims=True)); lo, hi = np.percentile(r[1:], [2.5, 97.5], axis=0); ok = (lo >= .95) & (hi <= 1.05); i = int(np.abs(np.log(r[0])).argmax()); print(f"model {f} {part} {n} shift {k:+d}: {len(I)} letters, integrity holds, ring {ok.sum()} of {len(ok)}, worst {RG[i]} {r[0][i]:.3f} [{lo[i]:.3f}, {hi[i]:.3f}], newly clipped {100 * np.mean(clip):.4f} %", flush=True)
                    if not ok.all(): fails.setdefault(f'model {f}', []).append((part, n, k, [RG[j] for j in np.flatnonzero(~ok)]))
    print('SHIFTS THAT MISS THE RING:', fails or 'none')
if __name__ == '__main__' and mode == 'shape':
    J = json.load(open(sys.argv[2])); TV, T12 = {0: float(sys.argv[3]), 1: float(sys.argv[4])}, float(sys.argv[5]); D = sp.D; rg = np.random.default_rng(3201)
    def read(P, n=1000): p, q, o = bs(sp, P, D, n, rg); lo, hi = np.percentile(o[1:], [2.5, 97.5]); return np.percentile(sp.cc(p[1:], q[1:]), 2.5), float(sp.dist(p[0], sp.REF)), lo, hi, o[0], float(sp.cc(p[0], sp.REF))
    for f in (1, 0):
        C, u, _ = rows(Z, f, 'PHerc0139', PICK[f]); c = J['cells'][f'{f} PHerc0139']; T22 = TV[f]; T = T12 if f == 1 else T22; ap = lambda A, c_, a_: np.array([mv(x, k) for x, k in zip(A, law(c_, a_, rg, len(A)))])
        for nm in ('no dial', 'dial, same rows (flattering)', 'dial, cross-fitted halves (DECIDES)'):
            O = []
            for _ in range(1 if nm == 'no dial' else 200):
                if nm == 'no dial': P = C
                elif 'same' in nm: P = ap(C, c['c'], c['a'])
                else:
                    z = rg.permutation(len(C)); h = z[:len(C) // 2], z[len(C) // 2:]; P = np.concatenate([ap(C[i], *centre(bs(sp, C[j], D, 300, rg)[2])[:2]) for i, j in (h, h[::-1])])
                O.append(read(P))
            O = np.array(O); ok = (O[:, 0] > 0) & (O[:, 1] <= sp.LIM) & (np.abs(O[:, 2:4]).max(1) <= T); print(f"model {f} on 0139, {len(C)} components, T {T}, {nm}: corr {np.median(O[:, 5]):.2f} (CI low {np.median(O[:, 0]):+.2f}), distance {np.median(O[:, 1]):.2f} (limit {sp.LIM:.2f}), offset {np.median(O[:, 4]):+.2f} [{np.median(O[:, 2]):+.2f}, {np.median(O[:, 3]):+.2f}] | law draws meeting corr {(O[:, 0] > 0).mean():.2f}, distance {(O[:, 1] <= sp.LIM).mean():.2f}, DEPTH {(np.abs(O[:, 2:4]).max(1) <= T).mean():.2f}, all three {ok.mean():.2f}", flush=True)
        o = []
        for _ in range(400): A = C[rg.integers(0, len(C), len(C))]; o.append(read(ap(A[rg.integers(0, len(A), 22)], c['c'], c['a'])))
        o = np.array(o); k = np.c_[o[:, 0] > 0, o[:, 1] <= sp.LIM, np.abs(o[:, 2:4]).max(1) <= T22]; print(f"model {f}: REPORT-ONLY forecast for V2 (22 components, T {T22}, law from its own rows, painter's mean uncertain): corr {k[:, 0].mean():.2f}, distance {k[:, 1].mean():.2f}, DEPTH {k[:, 2].mean():.2f}, all three {k.all(1).mean():.2f}", flush=True)
