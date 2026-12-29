"""Delta stage 1, RELATIVE to the no-ink base (the lead's request; the judge the test rules fbd81223 part A). CPU only; reads delta5's saved paintings, never paints.
Versions, each against the real crop of the same letter: X = delta; base = the SAME spot untouched; b2 = a SECOND untouched spot (same window, else same segment; hidden regions don't overlap) = the no-ink stand-in; paste / ptaper = real-papyrus controls.
collect -> OUT/R_<f>_<part>.npz ; report -> OUT/RELBASE.txt. Fixed before any of its numbers: relative A* bar = one-sided 95 % upper bound of |AUC(v) - .5| - |AUC(base) - .5| <= .05, joint bootstrap over components, 2,000 draws."""
import sys, os, types, time, hashlib
H = 'LABS/first_painters/code/cgen4'; SRC = 'DISK/prizes_renders/the painter lab/cgen5_delta/run'; OUT = 'DISK/prizes_renders/the painter lab/cgen5_relbase'
def load():
    sys.argv = [f'{H}/delta5.py', SRC, '--device', 'mps']; sys.path.insert(0, H); t = open(f'{H}/delta5.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('597da3d4'); d = types.ModuleType('delta5'); d.__file__ = f'{H}/delta5.py'; exec(compile(t[:t.index('\nfor f in (0, 1):')], d.__file__, 'exec'), d.__dict__)
    def no(*a): raise SystemExit('a painting is missing: nothing is painted here')
    d.run = no; d.DEV = 'cpu'; return d                         # DEV is set to cpu only AFTER the paintings are read, see collect
def collect(d, cnn):
    import numpy as np, torch; torch.set_num_threads(8); cg5, check5 = d.cg5, d.check5; P0 = cg5.Pack; hits = []
    class Pk(P0):
        def blank_for(self, *a, **k):
            h = super().blank_for(*a, **k)
            if h: hits.append((self.names[h[0]], h[1], h[2]))
            return h
    for f in (0, 1):
        for part in ('train', 'inner'):
            p = f'{OUT}/R_{f}_{part}{"_cnn" if cnn else ""}.npz'
            if os.path.exists(p): continue
            cg5.Pack = Pk; hits.clear(); I = d.items(f, part); cg5.Pack = P0; d.DEV = 'mps'; d.paint(I, 'b'); d.DEV = 'cpu'; P = P0(d.PACK, f, part); ix = {n: i for i, n in enumerate(P.names)}; S = cg5.S; H2 = [h for h in hits]; same2 = []
            for q in I:
                M, B = q['M'], q['b']['x']; q['X'] = d.deliver(B, M, q['ink_b'], q['zero_b']); assert np.array_equal(q['X'][:, ~M], B[:, ~M])
                h1 = next(h for h in H2 if h[0] == q['b']['win'] and np.array_equal(P.sv[ix[h[0]]][:, h[1]:h[1] + S, h[2]:h[2] + S], B)); r = np.random.default_rng([43, q['c']]); w = ix[q['d']['win']]; sib = [i for i in range(P.N) if P.segs[i] == P.segs[w] and i != w and P.pw[i] > 0]; q['b2'] = None
                for i in [w, *r.permutation(sib).tolist()]:
                    for _ in range(12):
                        h = P.blank_for(M, r, 1500, win=int(i))
                        if h is None: break
                        dy, dx = h[1] - h1[1], h[2] - h1[2]
                        if P.names[int(i)] == h1[0] and abs(dy) < S and abs(dx) < S:
                            a = np.zeros((3 * S, 3 * S), bool); a[S:2 * S, S:2 * S] = M
                            if (a[S + dy:2 * S + dy, S + dx:2 * S + dx] & M).any(): continue
                        sl = (slice(h[1], h[1] + S), slice(h[2], h[2] + S)); T = cg5.clean_t(P.t[int(i)][sl]); assert not T[M].any(); q['b2'] = dict(x=np.array(P.sv[int(i)][(slice(None),) + sl]), T=T, pap=P.pap[int(i)][sl], win=P.names[int(i)]); break
                    if q['b2'] is not None: break
                same2.append(q['b2'] is not None and q['b2']['win'] == q['d']['win'])
            R, (C, CM) = d.measure(I); has = np.array([q['b2'] is not None for q in I]); sc2 = np.array([check5.measure(q['b2']['x'], q['M'], q['K'], d.FF(q['b2'], q['M']))[1] if q['b2'] is not None else [np.nan] * 17 for q in I], float); t = time.time(); L = {}
            C['b2'] = [np.array(check5.crop96(q['b2']['x'] if q['b2'] is not None else q['b']['x'], q['M'])[0]) for q in I]
            for v in ('X', 'base', 'b2') if cnn else (): k = np.flatnonzero(has) if v == 'b2' else np.arange(len(I)); o = np.full((len(I), 2), np.nan); o[k] = check5.disc([C[v][i] for i in k], [C['real'][i] for i in k], [CM[i] for i in k], R['g'][k], 'cpu', 30); L['cnn_' + v] = o
            np.savez(p[:-4] + '.tmp.npz', st=R['st'], g=R['g'], sc=R['sc'], sc2=sc2, has=has, same=R['same'], same2=np.array(same2), **L); os.replace(p[:-4] + '.tmp.npz', p); print(f'{time.strftime("%T")} model {f} {part}: {len(I)} letters, b2 for {has.sum()} ({sum(same2)} in the letter\'s window), CNN {time.time() - t:.0f}s', flush=True)
def report(d):
    import numpy as np; det, check5, rd = d.det, d.check5, d.rd; vi, ix, auc = d.vi, d.ix, check5.auc; NB = 2000; LINES = []
    def say(s=''): LINES.append(s); print(s, flush=True)
    def scores(a, b, g):
        A, B = det.feats(a), det.feats(b); sa, sb = np.zeros(len(g)), np.zeros(len(g))
        for q in np.unique(g): t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = det.logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
        return sa, sb
    def rel(x, y, g):
        """x, y = (changed, real) scores of a version and of the base, same letters"""
        u = np.unique(g); by = [np.flatnonzero(g == q) for q in u]; rg = np.random.default_rng(0); D = lambda k: abs(auc(x[0][k], x[1][k]) - .5) - abs(auc(y[0][k], y[1][k]) - .5); v = [D(np.concatenate([by[q] for q in rg.integers(0, len(u), len(u))])) for _ in range(NB)]; return auc(*x), auc(*y), D(np.arange(len(g))), float(np.percentile(v, 95))
    say(f'relbase.py {d.m5(os.path.abspath(__file__))} | SCREEN on own windows, no held-out ground | filed w (2.5 / 1.5)'); CNT = {}
    for part in ('train', 'inner'):
        Z = {f: dict(np.load(next(q for q in (f'{OUT}/R_{f}_{part}_cnn.npz', f'{OUT}/R_{f}_{part}.npz') if os.path.exists(q)))) for f in (0, 1)}; ks = set(Z[0]) & set(Z[1]); Z = {f: {k: Z[f][k] for k in ks} for f in Z}; cat = {'model 0': Z[0], 'model 1': Z[1], 'pooled': {k: np.concatenate([np.char.add(f'm{f}_', Z[f][k]) if k == 'g' else Z[f][k] for f in (0, 1)]) for k in Z[0]}}
        for n, R in cat.items():
            say(); say(f"#### {part} {n}: letters {len(R['st'])}, components {len(set(R['g']))}, b2 in the letter's own window {int(R['same2'].sum())} of {int(R['has'].sum())}")
            for b in ('faint', 'mid', 'strong', 'ms', 'all'):
                j = np.arange(len(R['st'])) if b == 'all' else np.flatnonzero(np.isin(R['st'], ['mid', 'strong'] if b == 'ms' else [b])); g = R['g'][j]
                if len(j) < 4 or len(set(g)) < 3: continue
                s = R['sc'][j]; c = lambda v: s[:, vi[v]]; h = R['has'][j]; base = scores(c('base'), c('real'), g); row = []
                for v in ('X', 'paste', 'ptaper', 'plain'): a, _, D, U = rel(scores(c(v), c('real'), g), base, g); row.append(f'{v} {a:.3f} D {D:+.3f} ub {U:+.3f} {"pass" if U <= .05 else "FAIL"}')
                if h.sum() > 3 and len(set(g[h])) > 2: a, _, D, U = rel(scores(R['sc2'][j][h], c('real')[h], g[h]), scores(c('base')[h], c('real')[h], g[h]), g[h]); row.append(f'b2 {a:.3f} D {D:+.3f} ub {U:+.3f} {"pass" if U <= .05 else "FAIL"}')
                say(f'A* rel 17 stats {b:6s} base {auc(*base):.3f} | ' + ' | '.join(row)); row = []
                for v in ('X', 'b2') if 'cnn_X' in R else ():
                    k = np.isfinite(R['cnn_' + v][j]).all(1) & np.isfinite(R['cnn_base'][j]).all(1); a, y, D, U = rel(R['cnn_' + v][j][k].T, R['cnn_base'][j][k].T, g[k]); row.append(f'{v} {a:.3f} D {D:+.3f} ub {U:+.3f} {"pass" if U <= .05 else "FAIL"}')
                if row: say(f'A* rel CNN      {b:6s} base {y:.3f} | ' + ' | '.join(row))
                if b == 'ms': continue
                # (24)'s own texture and tail bars, for each version vs the real crop; and delta vs its own base
                lr = lambda x, y, g: check5.boot(g, lambda i: float(np.exp(np.mean(np.log(x[i] + 1e-6) - np.log(y[i] + 1e-6)))), 1000); df = lambda x, y, g: check5.boot(g, lambda i: float((x[i] - y[i]).mean()), 1000); bars = [(q, 'texture', d.ins(.9, 1.1), 'CI in .9-1.1', lr) for q in d.BR] + [('q1', 'tails', d.pt(3), '|point| <= 3', df), ('q99', 'tails', d.pt(3), '|point| <= 3', df), ('q999', 'tails', d.pt(5), '|point| <= 5', df), ('empty_bins', 'tails', d.zero_in, 'CI holds 0', df), ('zero', 'tails', d.zero_in, 'CI holds 0', df)]
                for q, ck, t, tx, fn in bars:
                    o = []
                    for v, x, y, k in (('X', c('X'), c('real'), slice(None)), ('base', c('base'), c('real'), slice(None)), ('b2', R['sc2'][j], c('real'), h), ('plain', c('plain'), c('real'), slice(None)), ('X_vs_base', c('X'), c('base'), slice(None))):
                        e = fn(x[k][:, ix[q]], y[k][:, ix[q]], g[k]); w = d.state(e, t, tx); CNT.setdefault((part, ck, v), []).append(w); o.append(f'{v} {d.fm(e)} {w}')
                    say(f'{ck:8s} {q:17s} {b:6s} ' + ' | '.join(o))
    say(); say("COUNTS over model 0, model 1, pooled x faint / mid / strong / all (the same cells as delta5's summary): met / missed / can't tell")
    for (part, ck, v), w in CNT.items(): say(f'{part:6s} {ck:8s} {v:10s} {w.count("met"):4d} / {w.count("MISS"):3d} / {w.count("open"):3d}  of {len(w)}')
    open(f'{OUT}/RELBASE.txt', 'w').write('\n'.join(LINES) + '\n')
if __name__ == '__main__':
    a = sys.argv[1:]; d = load()
    if 'collect' in a: collect(d, 'cnn' in a)
    if 'report' in a: report(d)
