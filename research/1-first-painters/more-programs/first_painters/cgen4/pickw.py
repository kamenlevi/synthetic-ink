"""The choice of w for delta painting: W_RULE.md version 2 (8c610a48) with the target of the judge the test rules section 1 (1810711c). Reads deltaw.py's PROFILES.npz; paints nothing; CPU, seconds.

R_m = sum_s c_ms a_ms / sum_s c_ms mu_s, scrolls s = 0139 / 0814 / other (by window name, as reffold.py).
  c_ms  share of scroll s among the mid + strong letters of the A3 cells model m paints = the fold it was not trained on: the frozen scorer's letters of SPLIT3.json (9a50c243, ground full255), training halves of both cells = the whole fold once
  a_ms  model m's mean added ink (absink's unit) on its inner mid + strong letters of scroll s; fewer than 5 inner components there: the pooled a_m, tagged
  mu_s  the scroll's mean real ink, REFFOLD.txt's point values (asserted from REF51)
CI: 2,000 joint draws: surface components of the painted letters (one redraw for all scrolls and w), and B's places redrawn within each scroll, which moves mu_s, q and the unit together. A draw whose target is <= 0 (0814's real ink is not resolved above 0) counts as R = +infinity; the share of such draws is printed."""
import os, sys, json, pickle, hashlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import deltaw as dw
S = dw.S; A3 = f'{S}/data/proxy4/grounds/full255'; FILED = 'LABS/checks/work/deliver_v8/preregs/the test rules'; assert dw.m5(FILED)[:8] == '1810711c' and dw.m5(f'{A3}/SPLIT3.json') == '9a50c243ad3e181ed336c78768dbcb63' and dw.m5(f'{S}/code/proxy4/RECIPE_A3.md')[:8] == '19afb408'
SCR = ('0139', '0814', 'other'); REFF = {'0139': 1.29, '0814': .33, 'other': .84}; GRID = dw.GRID; ND = 2000; scroll = lambda w: next((c for c in SCR[:2] if c in str(w)), 'other')
def counts():
    """model -> scroll -> mid + strong letters of the cells it paints"""
    J = json.load(open(f'{A3}/SPLIT3.json')); C = {}
    for m in (0, 1):
        f = 1 - m; cells = [q for q in J['cells'].values() if q['painter_fold'] == m]; assert len(cells) == 2 and {q['fold'] for q in cells} == {f}; W = [w for q in cells for w in q['train']]; assert len(W) == len(set(W)); U = pickle.load(open(f'{A3}/units3_f{f}.pkl', 'rb')); n = {w: 0 if U[w] is None else int((np.asarray(U[w]['tmed']) >= 208.).sum()) for w in W}; t = J['letters_total'][str(f)]; assert sum(n.values()) == t['mid'] + t['strong'], 'letters do not add up to SPLIT3.json'; C[m] = {s: sum(v for w, v in n.items() if scroll(w) == s) for s in SCR}
    return C
class Real:
    """REF51 in absink's unit, places redrawn within each scroll. Row 0 = as it is"""
    def __init__(s):
        p = f'{S}/data/cgen51/power/REF51.npz'; assert dw.m5(p) == dw.REFM; z = np.load(p); sc = np.array([scroll(w) for w in z['win']]); r = z['kind'] == 'real'; pl, g = np.unique(z['place'], return_inverse=True); ps = np.array([sorted(set(sc[g == i])) for i in range(len(pl))]); assert ps.shape[1] == 1, 'a place lies on two scrolls'; ps = ps[:, 0]; rg = np.random.default_rng([28, 1]); W = np.zeros((1 + ND, len(pl))); W[0] = 1
        for c in SCR: k = np.flatnonzero(ps == c); W[1:, k] = rg.multinomial(len(k), np.full(len(k), 1 / len(k)), ND)
        def mean(k): a = np.zeros((len(pl), 17)); n = np.zeros(len(pl)); np.add.at(a, g[k], z['prof'][k].astype(float)); np.add.at(n, g[k], 1); return (W @ a) / (W @ n)[:, None]
        s.q = mean(r); ink = s.q - mean(~r); s.unit = (ink * s.q).sum(1); s.mu = {c: ((mean(r & (sc == c)) - mean(~r & (sc == c))) * s.q).sum(1) / s.unit for c in SCR}; assert all(abs(s.mu[c][0] - REFF[c]) < .0051 for c in SCR), {c: s.mu[c][0] for c in SCR}
    def add(s, p): return (p * s.q).sum(-1) / s.unit                                         # p: (draws, 17)
ci = lambda v: [float(v[0]), *(float(x) for x in np.percentile(v[1:], [2.5, 97.5], method='nearest'))]; fm = lambda v: f'{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]'; excl = lambda v: not (v[1] <= 1 <= v[2])
def ratio(a, t): o = np.full(len(a), np.inf); k = t > 0; o[k] = a[k] / t[k]; return o
def choose(V, G):
    """V: w -> [R, lo, hi]. W_RULE version 2"""
    if G < 5: return 1., 'not chosen, too few components'
    if not excl(V[1.]): return 1., 'the CI of R at w = 1 includes 1'
    lg = {w: abs(np.log(v[0])) if 0 < v[0] < np.inf else np.inf for w, v in V.items()}; b = min(lg.values()); w = min((w for w in GRID if lg[w] <= b + .05), key=lambda w: (abs(w - 1), lg[w])); return w, 'R nearest to 1 in log' + ("; its CI still excludes 1: w can't fix the strength" if excl(V[w]) else '')
def decide(m, P, comp, scr, C, real):
    """P: w -> (letters, 17), the same letters for every w. -> lines, w"""
    u, g = np.unique(comp, return_inverse=True); D = np.vstack([np.ones(len(u)), np.random.default_rng([28, 2, m]).multinomial(len(u), np.full(len(u), 1 / len(u)), ND)])[:, g]; N = sum(C.values()); c = {s: C[s] / N for s in SCR}; G = {s: len(set(comp[scr == s])) for s in SCR}; fb = [s for s in SCR if c[s] > 0 and G[s] < 5]; tgt = sum(c[s] * real.mu[s] for s in SCR)
    def a_(p, k): w = D[:, k]; n = w.sum(1); n[n == 0] = np.nan; return real.add((w @ p[k]) / n[:, None])
    al = np.ones(len(comp), bool); L = [f'######## model {m}, paints A3 cells of fold {1 - m} | inner mid + strong letters {len(comp)}, components {len(u)}', 'c (A3 letters): ' + ', '.join(f'{s} {C[s]} = {c[s]:.3f}' for s in SCR) + ' | inner components (letters): ' + ', '.join(f'{s} {G[s]} ({int((scr == s).sum())})' for s in SCR), f'target, real ink of the painted papyrus: {fm(ci(tgt))}, draws with a target <= 0: {100 * (tgt[1:] <= 0).mean():.1f} %'] + [f'scroll {s} not measured; painter assumed not to adapt (pooled a used)' for s in fb]; V, rep = {}, {'a against pooled B (W_RULE\'s first target)': {}, 'pooled a / painted fold\'s target': {}, **{f'a on {s} / its real ink': {} for s in SCR}}
    for w in GRID:
        p = a_(P[w], al); num = np.zeros(1 + ND)
        for s in SCR:
            if c[s] == 0: continue
            if s in fb: num += c[s] * p
            else: q = a_(P[w], scr == s); num += c[s] * np.where(np.isfinite(q), q, p)             # a redraw without any component of that scroll falls back too
        V[w] = ci(ratio(num, tgt)); rep['a against pooled B (W_RULE\'s first target)'][w] = fm(ci(p)); rep['pooled a / painted fold\'s target'][w] = fm(ci(ratio(p, tgt)))
        for s in SCR: q = a_(P[w], scr == s) if G[s] >= 3 else None; rep[f'a on {s} / its real ink'][w] = 'n/a' if q is None else fm(ci(ratio(np.where(np.isfinite(q), q, q[0]), real.mu[s]))) + ('' if G[s] >= 5 else ' few')
    w, why = choose(V, len(u)); row = lambda t, v: f'{t:46s}' + ''.join(f'{v[w]:26s}' for w in GRID); L += [row('', {w: f'w {w:g}' for w in GRID}), row('R, DECIDES', {w: fm(v) for w, v in V.items()})] + [row('report-only: ' + t, v) for t, v in rep.items()] + [f'CHOICE model {m}: w = {w:g} ({why})', '']; return L, w
def main():
    C, real = counts(), Real(); a = sys.argv[1]
    if a == '--counts':
        for m in C: t = sum(C[m][s] / sum(C[m].values()) * real.mu[s] for s in SCR); print(f'model {m} paints fold {1 - m}: mid + strong letters {C[m]} | target {fm(ci(t))}, draws <= 0 {100 * (t[1:] <= 0).mean():.1f} %')
        return
    if a == '--selftest': return selftest(C, real)
    z = np.load(f'{a}/PROFILES.npz'); assert not bool(z['smoke']), 'smoke profiles: nothing to pick'; T = [f'Choice of w for delta painting | W_RULE.md {dw.RULE} (version 2) | filed (28) 1810711c | SPLIT3.json 9a50c243 | REF51 {dw.REFM[:8]} | PROFILES.npz {dw.m5(a + "/PROFILES.npz")} | pickw.py {dw.m5(os.path.abspath(__file__))}', 'inner windows, mid + strong letters, added ink only; a setting for a screen, no pass of anything', '']
    for m in (0, 1):
        P = {}; ref = None
        for w in GRID:
            k = np.flatnonzero((z['fold'] == m) & (z['part'] == 'inner') & (z['st'] != 'faint') & (z['setting'] == f'w {w:g}')); k = k[np.argsort(z['letter'][k], kind='stable')]; assert len(k), f'model {m}: w {w:g} is not painted'; ref = z['letter'][k] if ref is None else ref; assert np.array_equal(ref, z['letter'][k]), 'the letters differ between settings'; P[w] = z['prof'][k]
        T += decide(m, P, z['comp'][k], np.array([scroll(x) for x in z['win'][k]]), C[m], real)[0]
    t = '\n'.join(T) + '\n'; open(f'{a}/PICK.txt', 'w').write(t); print(t)
def selftest(C, real):
    """made-up deltas = k(w) x B's mean ink, with a known right answer"""
    r = np.random.default_rng(5); ink = real.q[0] * real.unit[0] / (real.q[0] @ real.q[0]); n = 60; comp = np.array([f'c{i % 12}' for i in range(n)]); scr = np.array(['0139' if i % 12 < 6 else '0814' if i % 12 < 11 else 'other' for i in range(n)]); ok = []
    mk = lambda k: {w: np.stack([ink * k(w) * (1 + .05 * e) for e in r.standard_normal(n)]) for w in GRID}; t1 = float(sum(C[1][s] / sum(C[1].values()) * real.mu[s][0] for s in SCR))
    def case(t, m, k, want, text, comp=comp, scr=scr): L, w = decide(m, mk(k), comp, scr, C[m], real); g = w == want and text in '\n'.join(L); ok.append(g); print('ok  ' if g else 'FAIL', t, '->', w)
    case('right strength at w = 1', 1, lambda w: t1 * w, 1., 'includes 1'); case('three times too strong at w = 1, right at .5', 1, lambda w: t1 * (1 if w == .5 else 3 * w), .5, 'nearest to 1'); case('a fifth at w = 1, right at 2', 1, lambda w: t1 * (.2 * w if w < 2 else w / 2), 2., 'nearest to 1'); case('never reaches 1', 1, lambda w: t1 * .05 * w, 2.5, "can't fix"); case('4 components: not chosen', 1, lambda w: 5 * w, 1., 'too few components', comp=np.array([f'c{i % 4}' for i in range(n)])); case('a scroll with 1 component falls back', 1, lambda w: t1 * w, 1., 'scroll other not measured')
    G = {.5: [.50, .4, .6], 1.: [.6, .5, .7], 1.5: [1.04, .9, 1.2], 2.: [1.01, .9, 1.2], 2.5: [1.3, 1.1, 1.5]}; w, _ = choose(G, 9); ok.append(w == 1.5); print('ok  ' if w == 1.5 else 'FAIL', 'tie within .05 goes to the w nearer 1 ->', w)
    x = np.array([[ink * .5] * 3]); g = abs(real.add(np.tile(ink, (1 + ND, 1)))[0] - 1) < 1e-9; ok.append(g); print('ok  ' if g else 'FAIL', "B's mean ink along q reads 1.0"); print('SELFTEST', 'PASS' if all(ok) else 'FAIL', len(ok)); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': main()
