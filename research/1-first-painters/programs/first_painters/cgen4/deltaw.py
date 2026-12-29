"""Arm DW: guidance w as the strength knob of delta painting, then T x 0.5, then checkpoints 5,000 / 10,000 (DIAG5.md, section 'Arm DW', and data/cgen51/W_RULE.md version 2, both older than the first number). SCREEN, own-fold windows only, no retraining, no held-out window, no ink reader.
Letters, base spots, noise seeds and sampler are delta5.py's own (597da3d4); its saved strength-0 paintings and its paintings at the filed w are read, never written.
  deltaw.py OUT DELTA5_DIR [--device mps] [--smoke]                 paints; after every block STRENGTH.txt (added ink) and PROFILES.npz (per letter) are rewritten. It picks nothing
  deltaw.py OUT DELTA5_DIR --report inner|train|late [--smoke]      CPU only, from the saved paintings: shape, ring, A* (absolute and relative, the test rules), texture, extremes
The choice of w is made elsewhere (pickw.py, from PROFILES.npz, by the judge the test rules); this file picks nothing."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, types, json, hashlib, time, re
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(os.path.dirname(H)); D5 = '597da3d415e90f315ce55dde93b88382'; REFM = '3a93c7809b4f55a1c18c2109852d949e'; RULE = '8c610a48bebb374126d4034f4ba05975'; GRID = (.5, 1., 1.5, 2., 2.5); m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); NBS = 2000
assert m5(f'{S}/data/cgen51/W_RULE.md') == RULE, 'W_RULE.md is not version 2'
def load5(src, dev, smoke):
    """delta5's definitions without its run (it has no main guard)"""
    p = f'{H}/delta5.py'; t = open(p, 'rb').read(); assert hashlib.md5(t).hexdigest() == D5, 'delta5.py is not the filed file'; t = t.decode(); d = types.ModuleType('delta5'); d.__file__ = p; a = sys.argv; sys.argv = [p, src, '--device', dev] + (['--smoke'] if smoke else []); sys.path.insert(0, H)
    try: exec(compile(t[:t.index('\nfor f in (0, 1):')], p, 'exec'), d.__dict__)
    finally: sys.argv = a
    return d
# ---------------------------------------------------------------- strength against reference B
class Ref:
    """REF51 (1,333 real mid + strong letters, 4 blanks each). add(p) = p . q / (mean ink . q), q = B's mean real profile: absink.py's formula. A group (fold, scroll, both) divides by that group's own mean real ink along the same q"""
    def __init__(self):
        p = f'{S}/data/cgen51/power/REF51.npz'; assert m5(p) == REFM; z = np.load(p); sc = {q['win']: q['sample'] for q in json.load(open(f'{S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; self.real = z['kind'] == 'real'; self.prof = z['prof'].astype(float); self.pl = np.unique(z['place'], return_inverse=True); self.fold = z['fold'].astype(str); self.scroll = np.array([sc[w] for w in z['win']]); self.W = np.random.default_rng([7, 51]).multinomial(len(self.pl[0]), np.ones(len(self.pl[0])) / len(self.pl[0]), size=NBS).astype(float); self.W = np.vstack([np.ones(len(self.pl[0])), self.W]); self.c = {}
    def mean(self, k):
        """mean profile of the rows k for the whole reference (row 0) and for every redraw of places"""
        a = np.zeros((len(self.pl[0]), 17)); n = np.zeros(len(self.pl[0])); np.add.at(a, self.pl[1][k], self.prof[k]); np.add.at(n, self.pl[1][k], 1)
        with np.errstate(all='ignore'): return (self.W @ a) / (self.W @ n)[:, None]
    def group(self, by, f, sc):
        """-> (q, ink of the group), both (1 + draws, 17), and the group's places"""
        key = {'pooled': (None, None), 'fold': (str(f), None), 'scroll': (None, sc), 'fold+scroll': (str(f), sc)}[by]
        if key not in self.c: k = np.ones(len(self.real), bool) if key[0] is None else self.fold == key[0]; k = k if key[1] is None else k & (self.scroll == key[1]); self.c[key] = (self.mean(k & self.real) - self.mean(k & ~self.real), len(set(self.pl[1][k & self.real]))) if (k & self.real).any() else (np.full((1 + NBS, 17), np.nan), 0)
        if 'q' not in self.c: self.c['q'] = self.mean(self.real)
        return self.c['q'], *self.c[key]
def draws(g):
    """component redraws, row 0 = everything once"""
    u, v = np.unique(g, return_inverse=True); return np.vstack([np.ones(len(v)), np.random.default_rng([3, 51]).multinomial(len(u), np.ones(len(u)) / len(u), size=NBS)[:, v]])
def added(ref, P, g, by, f, scroll):
    """mean added ink of the letters P (n, 17), target = 1 real mean ink of their group; components (painted side) and B's places are redrawn jointly -> [value, lo, hi]"""
    w = draws(g); q = ref.group('pooled', f, None)[0]; num = ((w @ P) * q).sum(1); den = sum((w[:, scroll == s].sum(1)) * (ref.group(by, f, s)[1] * q).sum(1) for s in np.unique(scroll)); v = num / den; return [float(v[0])] + ([float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])] if len(set(g)) > 2 else [None, None])
fm2 = lambda v: 'n/a' if v[0] is None or not np.isfinite(v[0]) else f'{v[0]:.2f} [' + ('n/a' if v[1] is None or not np.isfinite(v[1]) else f'{v[1]:.2f},{v[2]:.2f}') + ']'
def mask(t): return re.sub(r"(?<=[\s\[,.\-+])\d+|nan|n/a|same\b|CHANGED( \([^)]*\))?|can't tell|\bpass\b|\bFAIL\b|\bmet\b|\bMISS\b", '#', t)
def strength(OUT, smoke, head):
    """STRENGTH.txt from PROFILES.npz: the whole grid, no choice"""
    z = np.load(f'{OUT}/PROFILES.npz'); ref = Ref(); L = ['Arm DW: added ink of the delta, 1.0 = real mean ink. The whole grid; NOTHING IS CHOSEN HERE (pickw.py does that, by the judge the test rules)', head, f"W_RULE.md {RULE} (version 2) | PROFILES.npz {m5(f'{OUT}/PROFILES.npz')} | CI: components of the painted letters and places of B redrawn jointly, {NBS} draws", 'real mean ink of the groups along the same direction, as a share of pooled B (report-only): ' + ' ; '.join(f'{t} {fm2([x[0], *np.nanpercentile(x[1:], [2.5, 97.5])])} ({n} places)' for t, by, f, sc in [(f'fold {f}', 'fold', f, None) for f in (0, 1)] + [(s, 'scroll', 0, s) for s in np.unique(ref.scroll)] for q, k, n in [ref.group(by, f, sc)] for x in [(k * q).sum(1) / (ref.group('pooled', 0, None)[1] * q).sum(1)])]
    order = list(dict.fromkeys(z['setting'].tolist()))
    for f in (0, 1):
        for part in ('inner', 'train'):
            k0 = (z['fold'] == f) & (z['part'] == part)
            if not k0.any(): continue
            ms = z['st'] != 'faint'; k1 = k0 & ms & (z['setting'] == order[0]); L += ['', f"######## model {f}, {part} windows" + (' (they flatter the model)' if part == 'train' else ''), f"{'':17s}{'n / comp.':12s}{'mid + strong, pooled B':26s}{'mid':20s}{'strong':20s}{'faint':20s}{'letters 10/50/90 %':22s}{'against own fold':22s}{'against own scroll':22s}" + ''.join(f'{s:26s}' for s in sorted(set(z['scroll'][k0])))]
            for o in order:
                k = k0 & (z['setting'] == o); c = []
                if not k.any(): continue
                def cell(j, by='pooled'): return fm2(added(ref, z['prof'][j], z['comp'][j], by, f, z['scroll'][j])) if j.sum() > 2 else 'n/a'
                q0, i0, _ = ref.group('pooled', f, None); v = z['prof'][k & ms] @ q0[0] / (i0[0] @ q0[0]); L.append(f"{o:17s}{f'{(k & ms).sum()} / {len(set(z["comp"][k & ms]))}':12s}{cell(k & ms):26s}" + ''.join(f"{cell(k & (z['st'] == b)):20s}" for b in ('mid', 'strong', 'faint')) + f"{' / '.join(f'{x:.2f}' for x in np.percentile(v, [10, 50, 90])) if len(v) else 'n/a':22s}{cell(k & ms, 'fold'):22s}{cell(k & ms, 'scroll'):22s}" + ''.join(f"{cell(k & ms & (z['scroll'] == s), 'scroll') + f' n {(k & ms & (z["scroll"] == s)).sum()}':26s}" for s in sorted(set(z['scroll'][k0]))))
    L += ['', 'The last columns: letters of one scroll against that scroll\'s own real ink. Faint letters: B holds none, so 1.0 is no target for them. Settings after w 2.5 use delta5\'s letters only.']; t = '\n'.join(('SMOKE, NOT A RESULT | ' if smoke else 'SCREEN | ') + x for x in L) + '\n'; t = mask(t) if smoke else t; open(f'{OUT}/STRENGTH.txt', 'w').write(t); return t
def main():
    OUT = sys.argv[1]; opt = lambda k, e=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else e
    SRC, REP = sys.argv[2], opt('--report'); SMOKE = '--smoke' in sys.argv; DEV = sys.argv[sys.argv.index('--device') + 1] if '--device' in sys.argv else 'cpu'; d = load5(SRC, DEV, SMOKE)
    import torch; cg5, check5, det, rd, say = d.cg5, d.check5, d.det, d.rd, d.say; NB = 200 if SMOKE else 1000; os.makedirs(f'{OUT}/arms', exist_ok=True); ref = Ref(); q0, i0, _ = ref.group('pooled', 0, None); R, INK = q0[0], i0[0]; add = lambda p: p @ R / (INK @ R)
    OWN = {0: 2.5, 1: 1.5}; SUB = dict(faint=10, mid=20, strong=10); SWEEP = tuple(f'w {w:g}' for w in GRID); LATE = ('T x 0.5, w 1', 'step 5000, w 1', 'step 10000, w 1'); SCROLL = {q['win']: q['sample'] for q in d.MF['windows']}
    MORE = {f: dict(faint=2, mid=4, strong=2) for f in (0, 1)} if SMOKE else {0: dict(faint=8, mid=30, strong=16), 1: dict(faint=8, mid=41, strong=8)}   # inner letters for the choice: model 1 all there are (49 mid + strong), model 0 46 of 94, taken round-robin over its 16 components; all 94 would cost 10 more GPU minutes
    # ------------------------------------------------------------ letters, and delta5's paintings
    def letters(f, part):
        """delta5's letters with its saved paintings. Inner: all of them plus further mid and strong ones from the same draw (MORE). Training: 40 in delta5's own order: 10 faint, 20 mid, 10 strong, missing strong ones filled with mid"""
        I = d.items(f, part); old = {q['c'] for q in I}
        for s in range(0, len(I), 4):
            B = I[s:s + 4]; p = f'{SRC}/arms/b_m{f}_{part}_{s:03d}.npz'; key = hashlib.md5(json.dumps([[(q['c'], q['b']['win'], d.h8(q['b']['x']), d.h8(q['M']), d.h8(q['T'])) for q in B], d.STEPS, SAVED, d.CODE]).encode()).hexdigest(); assert os.path.exists(p), f'delta5 is not finished: {p}'; z = np.load(p); assert str(z['key']) == key, f'other letters or settings in {p}'
            for i, q in enumerate(B): q['ink'] = {f'w {OWN[f]:g}': z[f'ink_b_{i}']}; q['zero'] = {'final': z[f'zero_b_{i}']}; q['core'] = True
        if part == 'train' and not SMOKE:
            by = {b: [q for q in I if q['st'] == b] for b in SUB}; n = {b: min(SUB[b], len(by[b])) for b in SUB}; n['mid'] = min(len(by['mid']), n['mid'] + 40 - sum(n.values())); I = [q for b in SUB for q in by[b][:n[b]]]
        if part == 'inner':
            n, d.N['inner'] = d.N['inner'], MORE[f]; E = d.items(f, part); d.N['inner'] = n; J = {q['c']: q for q in I}; assert old <= {q['c'] for q in E} and all(d.h8(q['b']['x']) == d.h8(J[q['c']]['b']['x']) for q in E if q['c'] in J), 'the longer draw does not contain the same spots'; I += [dict(q, ink={}, zero={}, core=False) for q in E if q['c'] not in old]
        ms = [q for q in I if q['st'] != 'faint']; say(f'model {f} {part}: {len(I)} letters used,', {b: sum(q['st'] == b for q in I) for b in SUB}, f'| mid + strong {len(ms)} in {len({q["g"] for q in ms})} components | saved paintings loaded for {sum(q["core"] for q in I)}'); return I
    SAVED = opt('--saved', 'mps' if not SMOKE else 'cpu'); NET = {}
    def net(f, step):
        if (f, step) not in NET:
            NET.clear(); d.NET.clear()
            if step == 'final': NET[f, step] = d.net(f)
            else: o = f'{d.S}/data/pod_out/cgen5-f{f}/out'; n = f'fold{f}/ema_{int(step):06d}.pt'; assert d.m5(f'{o}/{n}') == json.load(open(f'{o}/RESULT_POD5.json'))['out_md5'][n]; k = rd.ckpt(f'{o}/{n}'); assert k['cfg']['fold'] == f and set(k['cfg']['wins']) == d.WIN(f, 'train'); m = cg5.build(tuple(k['cfg']['ch'])); m.load_state_dict(k['ema']); m.prior = torch.from_numpy(np.asarray(k['prior']['L'])); NET[f, step] = m.eval().to(DEV)
        return NET[f, step]
    def raw(f, step, w, J):
        """J = (letter, T inside M or None for strength 0) -> float values inside M, same noise seed as delta5"""
        n = net(f, step); n.w = float(w); T = [np.where(q['M'], 0, q['b']['T']).astype(np.uint8) if t is None else np.maximum(q['b']['T'], t) for q, t in J]; assert all(t is not None or not x[q['M']].any() for (q, t), x in zip(J, T)); v = d.gen(n, [q['b']['x'] for q, _ in J], [q['M'] for q, _ in J], T, [500000 + q['c'] for q, _ in J], [q['b']['pap'] for q, _ in J]); assert all(np.isfinite(x).all() for x in v); return [x.astype(np.float32) for x in v]
    def parse(name): step = name.split(',')[0][5:] if name.startswith('step') else 'final'; return step, 1. if ',' in name else float(name[2:]), name.startswith('T x')
    def paint(I, name):
        """paints what is not saved yet. In report mode a missing painting is an error"""
        f, part = I[0]['f'], I[0]['part']; step, w, half = parse(name)
        for what, k in (('zero', step), ('ink', name)):
            A = [q for q in I if k not in q[what]]; t0 = time.time(); nb = 0
            for s in range(0, len(A), 8):
                B = A[s:s + 8]; p = f"{OUT}/arms/{what}_{re.sub('[^a-z0-9.]+', '_', k)}_m{f}_{part}_{s:03d}.npz"; key = hashlib.md5(json.dumps([[(q['c'], d.h8(q['b']['x']), d.h8(q['M']), d.h8(q['T'])) for q in B], d.STEPS, SAVED, d.CODE, k, what, D5]).encode()).hexdigest()
                if os.path.exists(p) and str((z := np.load(p))['key']) == key: v = [z[str(i)] for i in range(len(B))]
                else:
                    assert not REP, f'not painted yet: {p}'; v = raw(f, step, w, [(q, None if what == 'zero' else np.rint(q['T'] * .5).astype(np.uint8) if half else q['T']) for q in B]); np.savez(p[:-4] + '.tmp.npz', key=key, **{str(i): x for i, x in enumerate(v)}); os.replace(p[:-4] + '.tmp.npz', p); nb += 1
                    if d.footprint() > 9: say('ABORT: footprint above 9 GB; finished batches are kept'); os._exit(3)
                for q, x in zip(B, v): q[what][k] = x
            if A: say(f'model {f} {part} {name}: {what}, {len(A)} letters, {nb} new batches, {time.time() - t0:.0f}s, {d.footprint():.1f} GB')
        for q in I: q.setdefault('dp', {})[name] = (q['ink'][name].astype(float) - q['zero'][step])[:, q['K'][q['M']]].mean(1)
    HEAD = f"DIAG5.md {m5(H + '/DIAG5.md')} | deltaw.py {m5(os.path.abspath(__file__))} | delta5.py {D5[:8]} | REF51 {REFM[:8]} | halo 20, {d.STEPS} steps"
    def save(G):
        """one row per letter and setting: everything the strength needs, so no repainting whatever the target"""
        rows = [(q, k) for I in G.values() for q in I for k in (*SWEEP, *LATE) if k in q.get('dp', {})]; rows.sort(key=lambda x: (*SWEEP, *LATE).index(x[1])); p = f'{OUT}/PROFILES.npz'; c = lambda fn, t=None: np.array([fn(q, k) for q, k in rows], t); np.savez(p[:-4] + '.tmp.npz', prof=c(lambda q, k: q['dp'][k]), setting=c(lambda q, k: k), letter=c(lambda q, k: q['c']), win=c(lambda q, k: q['d']['win']), base_win=c(lambda q, k: q['b']['win']), comp=c(lambda q, k: q['g']), fold=c(lambda q, k: q['f']), part=c(lambda q, k: q['part']), scroll=c(lambda q, k: SCROLL[q['d']['win']]), st=c(lambda q, k: q['st']), core=c(lambda q, k: q['core']), smoke=SMOKE, head=HEAD); os.replace(p[:-4] + '.tmp.npz', p); t = strength(OUT, SMOKE, HEAD + f', device {DEV}'); print(t if not SMOKE or REP is None and len(G) == 4 else '', flush=True); say('wrote STRENGTH.txt and PROFILES.npz,', len(rows), 'rows')
    NOTE = {}
    def same(I):
        """is delta5's painting reproduced here, and does strength 0 ignore w? 4 letters, w = 0.5 and 2.5 against the saved strength-0 painting; the filed w against the saved ink painting"""
        f = I[0]['f']; B = I[:4]; z = [raw(f, 'final', w, [(q, None) for q in B]) for w in (.5, 2.5)]; k = f'w {OWN[f]:g}'; i = raw(f, 'final', OWN[f], [(q, q['T']) for q in B]); a = max(float(np.abs(x - q['zero']['final']).max()) for v in z for x, q in zip(v, B)); b = max(float(np.abs(x - q['ink'][k]).max()) for x, q in zip(i, B)); assert a < .01 and b < .01, f'not delta5\'s paintings: {a} {b}'
        NOTE[f] = f'model {f}: strength 0 painted again at w 0.5 and 2.5 on 4 spots differs from the saved one by at most {a:.2g} grey, the filed {k} with ink by {b:.2g}. So strength 0 does not depend on w and the saved paintings are reused'; say('assert:', NOTE[f])
    # ------------------------------------------------------------ measuring
    MB = [f'band{a}-{b}' for a, b in check5.BANDS]; ix = d.ix; RG = ['sd'] + d.BR
    def crop(q, name, scale=1.):
        z = q['zero'][parse(name)[0]]; x = d.deliver(q['b']['x'], q['M'], z + scale * (q['ink'][name].astype(float) - z), z); assert np.array_equal(x[:, ~q['M']], q['b']['x'][:, ~q['M']]); return x
    def stats(x, q, Fb):
        M, K = q['M'], q['K']; Rg = M & ~cg5.dil(K, d.R_RING); a = check5.measure(x, M, K, Fb)[1]; g = check5.measure(x, Rg, K, Fb)[1]; return np.array(a), np.r_[g[1], g[5:9], a[9:14]], np.array(check5.measure(x, K, K, Fb)[1][5:9])
    def second(I):
        """B' of the test rules: another untouched blank spot in the window of the base spot, its M overlapping the base spot's M by less than 10 %; None if 1,500 draws find none"""
        P = cg5.Pack(d.PACK, I[0]['f'], I[0]['part'])
        for q in I:
            r = np.random.default_rng([42, q['c']]); e = P.pos(r, comp=q['c'], r=d.RH, mode='own'); sib = [i for i in range(P.N) if P.segs[i] == e['seg'] and i != e['wi'] and P.pw[i] > 0]
            for i in [e['wi'], *r.permutation(sib).tolist()]:
                if (h := P.blank_for(e['M'], r, 1500, win=int(i))): break
            i, y, x = h; at = lambda y, x: np.array(P.sv[i][:, y:y + cg5.S, x:x + cg5.S]); assert np.array_equal(at(y, x), q['b']['x']) and np.array_equal(e['M'], q['M']); q['b2'] = None; yy, xx = np.nonzero(q['M']); n = 0; r = np.random.default_rng([43, q['c']])
            while n < 1500 and q['b2'] is None:
                n += 1; h = P.blank_for(q['M'], r, 1, win=int(i))
                if h is None: continue
                a, b = yy + h[1] - y, xx + h[2] - x; k = (a >= 0) & (a < cg5.S) & (b >= 0) & (b < cg5.S)
                if q['M'][a[k], b[k]].sum() < .1 * len(yy): q['b2'] = at(*h[1:])
        say(f"second untouched spot found for {sum(q['b2'] is not None for q in I)} of {len(I)} letters")
    def base(I):
        second(I)
        for q in I:
            M = q['M']; q['Fb'] = d.FF(q['b'], M); pa, tp = det.controls(q['b']['x'], q['d']['x'], M); q['ctl'] = [np.array(check5.measure(x, M, q['K'], q['Fb'])[1]) if x is not None else np.full(17, np.nan) for x in (pa, tp, q['b2'])]; q['sb'] = stats(q['b']['x'], q, q['Fb']); q['sr'] = np.array(check5.measure(q['d']['x'], M, q['K'], d.FF(q['d'], M))[1]); q['sp'] = float(q['b']['x'][:, M].astype(float).std(1).mean())
    fine = lambda v, M: np.array([float(((d.cv2.GaussianBlur(v, (0, 0), a) - d.cv2.GaussianBlur(v, (0, 0), b))[M] ** 2).mean()) for a, b in check5.BANDS[:3]])
    def field(q, v): return np.ascontiguousarray(np.moveaxis(d.put(np.zeros((cg5.NL, *q['M'].shape), np.float32), q['M'], v), 0, -1))
    def measure(I, name, M1):
        """per letter. M1 = measurements of w 1, the comparison"""
        o = {k: [] for k in ('prof', 'a', 'ring', 'K', 'corr', 'k', 'rest', 'restfine', 'clip')}
        for q in I:
            z = q['zero'][parse(name)[0]]; dl = q['ink'][name].astype(float) - z; y = q['b']['x'][:, q['M']] + dl; o['prof'].append(dl[:, q['K'][q['M']]].mean(1)); s = stats(crop(q, name), q, q['Fb']); [o[k].append(v) for k, v in zip(('a', 'ring', 'K'), s)]; o['clip'].append(float(((y < -.5) | (y > 255.5)).mean())); d1 = q['ink']['w 1'].astype(float) - q['zero']['final']; k = float((dl * d1).sum() / (d1 * d1).sum()); e = dl - k * d1; o['k'].append(k); o['corr'].append(float(np.corrcoef(dl.ravel(), d1.ravel())[0, 1])); o['rest'].append(float(np.sqrt((e ** 2).mean()) / q['sp'])); o['restfine'].append(float(np.mean(fine(field(q, e.astype(np.float32)), q['M']) / (fine(field(q, q['b']['x'][:, q['M']].astype(np.float32)), q['M']) + 1e-6))))
        o = {k: np.array(v) for k, v in o.items()}; u = add(o['prof']); o['add'] = u; m1 = o if M1 is None else M1; o['twin'] = float(u.mean() / m1['add'].mean()); o['ta'] = np.array([stats(crop(q, 'w 1', o['twin']), q, q['Fb'])[0] for q in I]) if M1 is not None else o['a']; return o
    def report(f, part, I, MS, late=False):
        st, g = np.array([q['st'] for q in I]), np.array([q['g'] for q in I]); cells = {b: j for b in ('faint', 'mid', 'strong', 'mid+strong', 'all') for j in [np.arange(len(I)) if b == 'all' else np.flatnonzero(np.isin(st, b.split('+')))] if len(j) > 3 and len(set(g[j])) > 2}; W = {}
        for b, j in cells.items(): u, v = np.unique(g[j], return_inverse=True); r = np.random.default_rng(0); W[b] = np.stack([np.bincount(r.integers(len(u), size=len(u)), minlength=len(u))[v] for _ in range(NB)]).astype(float)   # the same redraws of components for every setting: paired
        def ci(b, fn): """fn(weights (n,) or (B, n)) -> value(s)"""; v = fn(W[b]); v = v[np.isfinite(v)]; return [float(fn(np.ones((1, len(cells[b]))))[0]), *(float(x) for x in np.percentile(v, [2.5, 97.5]))]
        mean = lambda x: lambda w: (w @ x) / w.sum(1); ratio = lambda x, y: lambda w: (w @ x) / (w @ y); lr = lambda x, y: lambda w: np.exp((w @ (np.log(x + 1e-6) - np.log(y + 1e-6))) / w.sum(1))
        def cor(P, Q):
            def fn(w): a = w @ P; c = w @ Q if Q.ndim == 2 else np.tile(Q, (len(w), 1)); a, c = a - a.mean(1, keepdims=True), c - c.mean(1, keepdims=True); return (a * c).sum(1) / np.sqrt((a * a).sum(1) * (c * c).sum(1))
            return fn
        fm = d.fm; sb = [np.array([q['sb'][i] for q in I]) for i in range(3)]; sr = np.array([q['sr'] for q in I]); O1 = MS['w 1']; J = cells['all']; L = [f'Arm DW, strength knobs of delta painting, model {f}, ' + ('TRAINING windows: they flatter the model' if part == 'train' else 'inner windows: never trained on, already used to choose w'), HEAD + f' | filed w of this model: {OWN[f]}', 'CI = whole surface components, the same redraws for every setting. In table 1 the reference is held fixed; STRENGTH.txt redraws it too. This screen chooses nothing.', ' | '.join(f'{b}: n {len(j)}, components {len(set(g[j]))}' for b, j in cells.items())]
        hd = lambda t, c, n=26: L.extend(['', t, f"{'':17s}" + ''.join(f'{x:{n}s}' for x in c)]); row = lambda a, c, n=26: L.append(f'{a:17s}' + ''.join(f'{x:{n}s}' for x in c))
        hd('1. Added ink (1.0 = real mean ink, reference B)', [*cells, 'letters 10 / 50 / 90 %', 'times that of w 1'])
        for k, o in MS.items(): row(k, [fm(ci(b, mean(o['add'][j])), 2) for b, j in cells.items()] + [' / '.join(f'{x:.2f}' for x in np.percentile(o['add'], [10, 50, 90])), fm(ci('all', ratio(o['add'], O1['add'])), 2)])
        hd('2. Shape of the delta (all letters)', ['depth corr, real ink', 'depth corr, w 1', 'voxel corr, w 1', 'rest rms / papyrus', 'rest fine / papyrus']); SUMM = {}
        for k, o in MS.items(): c1 = ci('all', cor(o['prof'], O1['prof'])); rs = ci('all', mean(o['rest'])); SUMM[k] = [c1, rs]; row(k, [fm(x) for x in (ci('all', cor(o['prof'], INK)), c1, ci('all', mean(o['corr'])), rs, ci('all', mean(o['restfine'])))])
        L.append("  rest = what remains of a letter's delta after the best multiple of its w 1 delta is taken out; share of the papyrus spread, and of its power in the three finest bands")
        hd('3. Ring bars of (d): X against its base, CI in .95-1.05; met of 10 per cell', [*cells, 'worst ratio, all letters'])
        for k, o in MS.items():
            c = []
            for b, j in cells.items(): v = [ci(b, lr(o['ring'][j][:, i], sb[1][j][:, i])) for i in range(10)]; c.append(f"{sum(x[1] >= .95 and x[2] <= 1.05 for x in v)} of 10")
            i = max(range(10), key=lambda i: abs(np.log(v[i][0]))); row(k, c + [f'{RG[i]} {fm(v[i])}'])
        def scores(a, b, g):
            """detector5.detect's own loop (frozen text, leave one component out), returning the scores it bootstraps"""
            A, B = det.feats(a), det.feats(b); u = np.unique(g); sa, sb_ = np.zeros(len(g)), np.zeros(len(g))
            for q in u: t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = det.logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb_[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
            assert abs(det.auc(sa, sb_) - det.detect(a, b, g, 1)[0]) < 1e-9; return sa, sb_
        def rel(x, real, b, g):
            """the test rules A: AUC of x and of the base against the same real crops, D = |AUC x - .5| - |AUC base - .5|, components redrawn jointly -> AUC x, D, one-sided 95 % upper bound"""
            w = draws(g); v = []
            for y in (x, b): p, q = scores(y, real, g); M_ = (p[:, None] > q) + .5 * (p[:, None] == q); v.append(((w @ M_) * w).sum(1) / w.sum(1) ** 2)
            D = np.abs(v[0] - .5) - np.abs(v[1] - .5); return [float(v[0][0]), *(float(z) for z in np.percentile(v[0][1:], [2.5, 97.5]))], float(D[0]), float(np.percentile(D[1:], 95))
        hd('4. A*, 17-statistic detector: AUC against the same letter\'s real crop | D = |AUC - .5| minus the base\'s, its one-sided 95 % upper bound; pass if <= .05 (the test rules A)', cells, 54); ctl = np.array([q['ctl'] for q in I])
        def arow(name, X, want=None, bar=None):
            c = []
            for b, j in cells.items():
                k = j[np.isfinite(X[j]).all(1)]
                if len(k) < 4 or len(set(g[k])) < 3: c.append('n/a'); continue
                a, D, u = rel(X[k], sr[k], sb[0][k], g[k]); ok = 'pass' if u <= .05 else 'FAIL'; c.append(f"{fm(a)}" + (f" {'met' if a[1] > bar else 'MISS'}" if bar else '') + (f' | {D:+.3f} <{u:+.3f} {ok}' if name != 'base, no ink' else '') + (f' n{len(k)}' if len(k) < len(j) else ''))
            row(name, c, 54)
        arow('base, no ink', sb[0]); arow('paste', ctl[:, 0], bar=.90); arow('taper paste', ctl[:, 1], bar=.80); arow("second spot B'", ctl[:, 2])
        for k, o in MS.items(): arow(k, o['a'])
        L.append("  needed for the row to mean anything: paste and taper paste FAIL here and meet their own AUC bars (> .90, > .80), B' passes. The detector is leave-one-component-out (not place halves), its sign comes from the training components; the scores are fixed and only bootstrapped, not refitted. No CNN and no pooled row: each model has its own w")
        hd('5. Texture inside M, paired, all letters: X / its own base', ['sd'] + MB)
        for k, o in MS.items(): row(k, [fm(ci('all', lr(o['a'][:, ix[s]], sb[0][:, ix[s]]))) for s in ['sd'] + MB])
        hd('   the same on the inked area K only', MB)
        for k, o in MS.items(): row(k, [fm(ci('all', lr(o['K'][:, i], sb[2][:, i]))) for i in range(4)])
        hd('   X / scaled twin: the w 1 delta times one factor, so that both add the same mean ink. 1 = only the strength differs', ['factor'] + ['sd'] + MB)
        for k, o in MS.items():
            if k == 'w 1': continue
            v = [ci('all', lr(o['a'][:, ix[s]], o['ta'][:, ix[s]])) for s in ['sd'] + MB]; row(k, [f"{o['twin']:.2f}"] + [fm(x) for x in v]); c1, rs = SUMM[k]; bad = [s for s, x in zip(['sd'] + MB, v) if x[1] > 1.05 or x[2] < .95]; ok = all(x[1] >= .95 and x[2] <= 1.05 for x in v); tx = 'CHANGED (' + ', '.join(bad) + ')' if bad else 'same' if ok else "can't tell"; sh = 'same' if c1[1] >= .95 else 'CHANGED' if c1[2] < .95 else "can't tell"; pa = 'same' if rs[2] < .05 else 'CHANGED' if rs[1] > .05 else "can't tell"; SUMM[k] += [tx, sh, pa]
        hd('6. Extremes inside M', ['exactly 0, %', 'darkest 1 % (q1)', 'q99', 'newly clipped, %']); e = lambda a, c: [f"{100 * a[:, ix['zero']].mean():.4f}", f"{a[:, ix['q1']].mean():.1f}", f"{a[:, ix['q99']].mean():.1f}", c]; row('real letter', e(sr, '')); row('base, no ink', e(sb[0], '')); [row(k, e(o['a'], f"{100 * o['clip'].mean():.4f}")) for k, o in MS.items()]
        L += ['', 'READING by DIAG5.md, against w 1 (all letters)'] + [f'  {k:17s} strength x {MS[k]["twin"]:.2f} | texture at equal strength: {v[2]} | depth shape: {v[3]} | voxel pattern: {v[4]}' for k, v in SUMM.items() if k != 'w 1']; t = '\n'.join(d.TAG + x for x in L) + '\n'
        if SMOKE: t = mask(t)
        p = f"{OUT}/REPORT_DW_model{f}_{part}{'_late' if late else ''}.txt"; open(p, 'w').write(t); print(t if not SMOKE or (f, part, late) == (0, 'inner', False) else '', flush=True); say('wrote', p, d.m5(p))
    # ------------------------------------------------------------ run
    G = {}; done = lambda n: (open(f'{OUT}/DONE_{n}', 'w').write(HEAD), say(n, 'painted'))
    if REP:
        for part in ('inner', 'train') if REP == 'late' else (REP,):
            for f in (0, 1): I = letters(f, part); names = ('w 1', *LATE) if REP == 'late' else SWEEP; paint(I, 'w 1'); I = [q for q in I if q['core']] if REP == 'late' else I; [paint(I, k) for k in names[names[0] == 'w 1':]]; base(I); M1 = measure(I, 'w 1', None); report(f, part, I, {k: M1 if k == 'w 1' else measure(I, k, M1) for k in names}, REP == 'late')
        return say('DONE')
    for part in ('inner', 'train'):
        for f in (0, 1): G[f, part] = letters(f, part)
        for names in (('w 1', 'w 2'), ('w 0.5', 'w 1.5', 'w 2.5')):
            for f in (0, 1):
                if part == 'inner' and f not in NOTE: same(G[f, part])
                [paint(G[f, part], k) for k in names]; save(G)
        done(part)
    for k in LATE:
        for part in ('inner', 'train'):
            for f in (0, 1): paint([q for q in G[f, part] if q['core']], k)
        save(G)
    done('late'); say('DONE')
if __name__ == '__main__': main()
