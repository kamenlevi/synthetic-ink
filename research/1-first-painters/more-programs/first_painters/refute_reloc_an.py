"""REFUTER report-only analysis (dev tag the painter lab-PC-dev3 only) of faint_diag percrop dumps: blank-set and selection effects on the relocation claim.
"""
import json, sys, zlib, numpy as np
P = 'LABS/first_painters/data/obs_dev/'
BINS = ('faint', 'mid', 'strong')
def load(f): return json.load(open(P + f + '.percrop.json'))['rows']
def weights(ds):
    w = np.zeros(len(ds))
    for b in BINS:
        for y in (0, 1):
            ix = [i for i, d in enumerate(ds) if d['st'] == b and (d['kind'] == 'real') == y]; nb = sum(d['st'] == b for d in ds)
            if ix: w[ix] = nb / (2. * len(ix))
    return w / w.mean()
def fit_lr(Xtr, wtr, ytr, Xte, lam, iters=50):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; X, Xt = (Xtr - mu) / sd, (Xte - mu) / sd
    X = np.hstack([X, np.ones((len(X), 1))]); Xt = np.hstack([Xt, np.ones((len(Xt), 1))]); b = np.zeros(X.shape[1]); reg = lam * np.eye(X.shape[1]); reg[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); gr = X.T @ (wtr * (p - ytr)) / len(ytr) + reg @ b; Hs = (X * (wtr * p * (1 - p))[:, None]).T @ X / len(ytr) + reg
        b -= np.linalg.solve(Hs + 1e-9 * np.eye(len(b)), gr)
    return Xt @ b
def score(train, test):
    """train real-vs-blank on rows of fold != h, score test rows of fold h."""
    sc = {}
    for h in (0, 1):
        tr = [r for r in train if r['fold'] != h and r['kind'] in ('real', 'blank')]; te = [r for r in test if r['fold'] == h]
        if not te: continue
        s = fit_lr(np.array([r['a3'] for r in tr]), weights(tr), np.array([r['kind'] == 'real' for r in tr], float), np.array([r['a3'] for r in te]), 1. / len(tr))
        for r, v in zip(te, s): sc[id(r)] = v
    return sc
def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    return float(((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])).mean()) if len(p) and len(n) else np.nan
def boot_diff(rows, sc, A_, B_, nd=1000, tag='refute'):
    """segment-block bootstrap of AUC(A_ vs blank) - AUC(B_ vs blank); A_, B_, blank are row lists (subsets of rows)."""
    segs = sorted({r['seg'] for r in rows}); rng = np.random.default_rng(zlib.crc32(tag.encode())); out = []
    by = lambda L: {s: [sc[id(r)] for r in L if r['seg'] == s] for s in segs}
    a, b, bl = by(A_), by(B_), by([r for r in rows if r['kind'] == 'blank'])
    for _ in range(nd):
        d = [segs[i] for i in rng.integers(len(segs), size=len(segs))]
        g = lambda D: sum((D[s] for s in d), [])
        out.append(auc(g(a), g(bl)) - auc(g(b), g(bl)))
    out = np.array(out); out = out[~np.isnan(out)]; return np.percentile(out, [2.5, 97.5])
if __name__ == '__main__':
    A, T = load('faintdiag_dev3_A'), load('faintdiag_dev3_tp_replace')
    # (0) reproduce
    for nm, R in (('synthA', A), ('tp', T)):
        sc = score(R, R); F = [r for r in R if r['st'] == 'faint']
        g = lambda k: [sc[id(r)] for r in F if r['kind'] == k]
        print(f'[repro {nm}] faint real-blank {auc(g("real"), g("blank")):.3f}  syn-blank {auc(g("synth"), g("blank")):.3f}  (dump sc_pc: {auc([r["sc_pc"] for r in F if r["kind"]=="real"], [r["sc_pc"] for r in F if r["kind"]=="blank"]):.3f})')
    # (a) blank-set swap: real crops identical in both runs; evaluate real faint vs each blank set with each model
    for mn, M in (('model_tp', T), ('model_A', A)):
        for bn, B in (('blanks_tp', T), ('blanks_A', A)):
            test = [r for r in T if r['kind'] == 'real'] + [r for r in B if r['kind'] == 'blank']
            sc = score(M, test); F = [r for r in test if r['st'] == 'faint']
            print(f'[a] {mn} on {bn}: real faint vs blank AUC {auc([sc[id(r)] for r in F if r["kind"]=="real"], [sc[id(r)] for r in F if r["kind"]=="blank"]):.3f}')
    # (c) selection: within tp run, real faint crops of units that DID transplant vs not
    sc = score(T, T); F = [r for r in T if r['st'] == 'faint']
    tpu = {r['real_uid'] for r in F if r['kind'] == 'synth'}
    re_s = [r for r in F if r['kind'] == 'real' and r['uid'] in tpu]; re_n = [r for r in F if r['kind'] == 'real' and r['uid'] not in tpu]
    bl = [r for r in F if r['kind'] == 'blank']; sy = [r for r in F if r['kind'] == 'synth']
    s = lambda L: [sc[id(r)] for r in L]
    print(f'[c] tp-run faint: units transplanted {len(tpu)} / {len({r["uid"] for r in F if r["kind"]=="real"})}; real crops of transplanted units n={len(re_s)} AUC vs blank {auc(s(re_s), s(bl)):.3f}; '
          f'non-transplanted n={len(re_n)} AUC {auc(s(re_n), s(bl)):.3f}; relocated n={len(sy)} AUC {auc(s(sy), s(bl)):.3f}')
    print(f'    tmed real-transplanted {np.mean([r["tmed"] for r in re_s]):.1f} vs not {np.mean([r["tmed"] for r in re_n]):.1f}; relocated tmed {np.mean([r["tmed"] for r in sy]):.1f}; unk {np.median([r["unk"] for r in re_s]):.0f}/{np.median([r["unk"] for r in re_n]):.0f}/{np.median([r["unk"] for r in sy]):.0f}')
    ci = boot_diff(F, sc, sy, re_s, tag='c1'); print(f'    relocated - real(same units) AUC diff {auc(s(sy), s(bl)) - auc(s(re_s), s(bl)):+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    ci = boot_diff(F, sc, re_s, re_n, tag='c2'); print(f'    real transplanted - real non-transplanted diff {auc(s(re_s), s(bl)) - auc(s(re_n), s(bl)):+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}]')
    # unit-level paired: mean score relocated vs real per unit
    import collections
    ur = collections.defaultdict(list); us = collections.defaultdict(list)
    for r in re_s: ur[r['uid']].append(sc[id(r)])
    for r in sy: us[r['real_uid']].append(sc[id(r)])
    d = np.array([np.mean(us[u]) - np.mean(ur[u]) for u in tpu if u in ur]); print(f'    per-unit mean score relocated - in place: mean {d.mean():+.3f}, frac>0 {np.mean(d > 0):.2f}, n {len(d)}')
    # same comparison for synth run: real crops of units with synth vs all
    scA = score(A, A); FA = [r for r in A if r['st'] == 'faint']; blA = [r for r in FA if r['kind'] == 'blank']
    reA_s = [r for r in FA if r['kind'] == 'real' and r['uid'] in tpu]; syA = [r for r in FA if r['kind'] == 'synth']; syA_s = [r for r in syA if r['real_uid'] in tpu]
    sA = lambda L: [scA[id(r)] for r in L]
    print(f'[c] synth run restricted to the tp-surviving units: real {auc(sA(reA_s), sA(blA)):.3f} (n {len(reA_s)}) syn {auc(sA(syA_s), sA(blA)):.3f} (n {len(syA_s)}); all real {auc(sA([r for r in FA if r["kind"]=="real"]), sA(blA)):.3f} all syn {auc(sA(syA), sA(blA)):.3f}')
    # (a2) common blanks: score BOTH synthetic sets (gen synth from run A, relocated from tp run) and real with one model on one blank set
    import os
    Z = {z: load(f'refute_dev3_tpzero_{z}') for z in ('replace', 'identity') if os.path.exists(P + f'refute_dev3_tpzero_{z}.percrop.json')}
    for mn, M in (('model_tp+blanks_tp', T), ('model_A+blanks_A', A)):
        sides = dict(real=[r for r in T if r['kind'] == 'real'], gen_synth=[r for r in A if r['kind'] == 'synth'], reloc=[r for r in T if r['kind'] == 'synth'],
                     **{f'zero_{z}': [r for r in R if r['kind'] == 'synth'] for z, R in Z.items()})
        test = sum(sides.values(), []) + [r for r in M if r['kind'] == 'blank']; sc = score(M, test)
        F = [r for r in test if r['st'] == 'faint']; bl = [r for r in F if r['kind'] == 'blank']; s = lambda L: [sc[id(r)] for r in L]
        print(f'[a2] {mn}: ' + '  '.join(f'{k} {auc(s([r for r in v if r["st"]=="faint"]), s(bl)):.3f} (n {sum(r["st"]=="faint" for r in v)})' for k, v in sides.items()))
        # restricted to the units that relocated successfully (and, for zero, that also zero-transplanted)
        Fr = lambda L, U: [r for r in L if r['st'] == 'faint' and (r.get('real_uid') or r['uid']) in U]
        U = {r['real_uid'] for r in sides['reloc'] if r['st'] == 'faint'}
        for z in Z: U &= {r['real_uid'] for r in sides[f'zero_{z}'] if r['st'] == 'faint'}
        rows_ = Fr(test, U) + bl
        out = {k: auc(s(Fr(v, U)), s(bl)) for k, v in sides.items() if k != 'gen_synth'}
        print(f'      common units n={len(U)}: ' + '  '.join(f'{k} {v:.3f}' for k, v in out.items()))
        for k in [k for k in sides if k.startswith('zero_')] + ['reloc']:
            for base in ['real'] + ([k2 for k2 in sides if k2.startswith('zero_') and k2 != k] if k == 'reloc' else []):
                ci = boot_diff(rows_ + [], sc, Fr(sides[k], U), Fr(sides[base], U), tag=f'{mn}{k}{base}')
                print(f'      {k} - {base}: {out[k] - out[base]:+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}]')
