"""Report-only analysis of faint_diag.py's OUT.percrop.json (dev tag only): real vs synthetic faint crops; segment-block bootstrap CIs (1000 draws)."""
import sys, json, zlib
import numpy as np
from scipy.stats import rankdata
P = sys.argv[1]; ST = sys.argv[2] if len(sys.argv) > 2 else 'faint'
D = json.load(open(P)); R = D['rows']; FN = D['a3_features']
IDX = {it['name']: it for it in json.load(open('LABS/first_painters/data/cbank/PLACE_Bll/INDEX.json'))['items']}
rows = [r for r in R if r['st'] == ST]
for r in rows:
    r['wid'] = r['unk'] / r['unr'] if r.get('unr') else None
    c = r['comp'] if r['kind'] == 'real' else r.get('src')
    r['cnpx'] = IDX[c]['npx'] if c in IDX else None; r['cwidth'] = IDX[c]['width'] if c in IDX else None
    r['frag'] = r['unk'] / r['cnpx'] if (r['cnpx'] and r.get('unk')) else None
    r['Pc32'] = r['a3'][0]; r['Pc64'] = r['a3'][4]; r['Pc32max'] = r['a3'][1]; r['ring'] = (64 * 64 * r['Pc64'] - 32 * 32 * r['Pc32']) / (64 * 64 - 32 * 32)
SEGS = sorted({r['seg'] for r in rows}); rng = np.random.default_rng(zlib.crc32(b'faintdiag')); DR = [rng.integers(len(SEGS), size=len(SEGS)) for _ in range(1000)]
def get(kind, key): return [(r['seg'], r[key]) for r in rows if r['kind'] == kind and r.get(key) is not None]
def bmean(kind, key, draws=DR):
    v = get(kind, key); by = {s: [x for g, x in v if g == s] for s in SEGS}
    out = [np.mean(sum((by[SEGS[i]] for i in d), [])) if sum(len(by[SEGS[i]]) for i in d) else np.nan for d in draws]; return np.array(out)
def q(kind, key): v = np.array([x for _, x in get(kind, key)], float); return f'n={len(v)} mean={v.mean():.3f} p10/50/90={np.percentile(v, 10):.3f}/{np.median(v):.3f}/{np.percentile(v, 90):.3f}' if len(v) else 'n=0'
def wauc(pos, neg, wp=None, wn=None):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); wp = np.ones(len(pos)) if wp is None else np.asarray(wp, float); wn = np.ones(len(neg)) if wn is None else np.asarray(wn, float)
    if not len(pos) or not len(neg) or wp.sum() == 0: return np.nan
    g = (pos[:, None] > neg[None]) + .5 * (pos[:, None] == neg[None]); return float((wp[:, None] * wn[None] * g).sum() / (wp.sum() * wn.sum()))
def sel(kind, key='sc_pc'): return [r for r in rows if r['kind'] == kind and r.get(key) is not None]
def ci_of(fn):
    v = []
    for d in DR:
        segs = [SEGS[i] for i in d]; cnt = {s: segs.count(s) for s in set(segs)}; v.append(fn(cnt))
    v = np.array(v); v = v[~np.isnan(v)]; return f'[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]'
def rep(rs, cnt): return [r for r in rs for _ in range(cnt.get(r['seg'], 0))]
print(f'=== bin {ST}: n real {len(sel("real"))} synth {len(sel("synth"))} blank {len(sel("blank"))}')
print('\n-- covariates (per crop) real | synth | diff(real-syn) segment-boot CI')
for key in ('tmed', 'unk', 'unr', 'wid', 'cnpx', 'cwidth', 'frag', 'own', 'mask_frac', 'oth64', 'oth128', 'oth256', 'Pc32', 'Pc32max', 'Pc64', 'ring', 'Pctx256', 'sc_pc', 'b'):
    a, b_ = bmean('real', key), bmean('synth', key); dd = a - b_; dd = dd[~np.isnan(dd)]
    print(f'{key:9s} R {q("real", key)}\n          S {q("synth", key)}\n          B {q("blank", key)}\n          diff CI [{np.percentile(dd, 2.5):.3f}, {np.percentile(dd, 97.5):.3f}]  AUC(real>syn)={wauc([x for _, x in get("real", key)], [x for _, x in get("synth", key)]):.3f}')
re, sy, bl = sel('real'), sel('synth'), sel('blank')
f = lambda rs: [r['sc_pc'] for r in rs]
print('\n-- probe score sc_pc: AUC real-vs-blank', round(wauc(f(re), f(bl)), 3), ci_of(lambda c: wauc(f(rep(re, c)), f(rep(bl, c)))),
      ' syn-vs-blank', round(wauc(f(sy), f(bl)), 3), ci_of(lambda c: wauc(f(rep(sy, c)), f(rep(bl, c)))), ' syn-vs-real', round(wauc(f(sy), f(re)), 3), ci_of(lambda c: wauc(f(rep(sy, c)), f(rep(re, c)))))
for j, nm in ((0, 'P_c32_mean'), (1, 'P_c32_max'), (4, 'P_c64_mean')):
    g = lambda rs: [r['a3'][j] for r in rs]
    print(f'   raw {nm}: real-vs-blank {wauc(g(re), g(bl)):.3f} syn-vs-blank {wauc(g(sy), g(bl)):.3f} syn-vs-real {wauc(g(sy), g(re)):.3f}')
bs = np.array(f(bl))
for qq in (50, 90, 95):
    t = np.percentile(bs, qq); print(f'   frac above blank p{qq}: real {np.mean(np.array(f(re)) > t):.2f}  synth {np.mean(np.array(f(sy)) > t):.2f}')
print('   mixture pi (real = pi*syn + (1-pi)*blank-like):', round((wauc(f(re), f(bl)) - .5) / (wauc(f(sy), f(bl)) - .5), 2))
# reweighting: syn crops reweighted to the real crop distribution of covariate key (quartiles on pooled), and real reweighted to syn
print('\n-- reweighting syn -> real distribution of a covariate (quartile strata on pooled real+syn); AUC syn-vs-blank (target real .xx)')
for key in ('tmed', 'unk', 'unr', 'wid', 'frag', 'cnpx', 'own', 'mask_frac', 'oth64', 'oth128', 'oth256', 'ring', 'Pctx256', 'b'):
    rr = [r for r in re if r.get(key) is not None]; ss = [r for r in sy if r.get(key) is not None]
    if len(rr) < 20 or len(ss) < 20: continue
    edges = np.percentile([r[key] for r in rr + ss], [25, 50, 75])
    sr = np.searchsorted(edges, [r[key] for r in rr], 'right'); ssy = np.searchsorted(edges, [r[key] for r in ss], 'right')
    pr = np.bincount(sr, minlength=4) / len(rr); ps = np.bincount(ssy, minlength=4) / len(ss)
    w_s = (pr / np.maximum(ps, 1e-9))[ssy]; w_r = (ps / np.maximum(pr, 1e-9))[sr]
    a_s = wauc([r['sc_pc'] for r in ss], f(bl), w_s); a_r = wauc([r['sc_pc'] for r in rr], f(bl), w_r)
    def cifn(c):
        s2 = rep(ss, c); r2_ = rep(rr, c); b2 = rep(bl, c)
        if not s2 or not r2_: return np.nan
        e = np.searchsorted(edges, [r[key] for r in s2], 'right'); ws = (pr / np.maximum(ps, 1e-9))[e]
        return wauc([r['sc_pc'] for r in s2], f(b2), ws) - wauc([r['sc_pc'] for r in r2_], f(b2))
    print(f'{key:9s} pr={np.round(pr, 2)} ps={np.round(ps, 2)}  syn->real wAUC {a_s:.3f} | real->syn wAUC {a_r:.3f} | diff(syn_rw - real) CI {ci_of(cifn)}')
# within-real: what predicts low score
print('\n-- Spearman with sc_pc within real / within synth')
from scipy.stats import spearmanr
for key in ('tmed', 'unk', 'unr', 'wid', 'frag', 'own', 'oth128', 'oth256', 'ring', 'b'):
    a = [(r[key], r['sc_pc']) for r in re if r.get(key) is not None]; b_ = [(r[key], r['sc_pc']) for r in sy if r.get(key) is not None]
    print(f'{key:9s} real rho {spearmanr(*zip(*a))[0]:+.2f}  synth rho {spearmanr(*zip(*b_))[0]:+.2f}')
