"""ntcount3.py: the count of the test page. Taught on one half of the roll (by scan height), judged on the other, both ways round. Every teaching set holds the same 200 untouched twins and 38 real strokes; an arm adds 200 crops of its kind. Rows less the mean of their crop's labelled blocks, one ridge strength (3) for all arms, as the test page.
THE NUMBER: mean over DRAWS lots of the 38 (and of the 200 real), all 200 hosts, all judge windows. ITS ERROR: REPS times hosts, real strokes and judge windows drawn again with replacement (12 lots of 38 inside each), the spread of these; so the luck of the made set is in it.
  ntcount3.py count      ROWS=dry: raw greys, tests the path | EVEN=1: only the five sheets of the open half | PLANT=seam: one half of the nought's hosts in the seat of 'both', the other half as the nought (must not teach). Real strokes in made ink's seat are an arm of every count"""
import os, sys, json, time, glob; H = 'LABS/ownink'; sys.path.insert(0, H); os.environ.setdefault('OMP_NUM_THREADS', '1'); import numpy as np; from scipy.linalg import cho_factor, cho_solve; from scipy.linalg.blas import ssyrk; from scipy.stats import t as student; N = f'{H}/nt3'; BIG = 'DISK/Prizes/OWNINK/NT3'; RD = os.environ.get('ROWS', 'r'); EVEN = os.environ.get('EVEN') == '1'; PLANT = os.environ.get('PLANT', ''); LAM = 3.; FEW, MORE = 38, 200; SD = ('low', 'high'); DRAWS = int(os.environ.get('DRAWS', 12)); REPS = int(os.environ.get('REPS', 40)); INNER = int(os.environ.get('INNER', 12)); W4 = .25; OPEN5 = {23, 34, 47, 51, 53}; MADE = ('both', 'lot', 'nf', 'film', 'seam', 'fmov')
def blocks(l): q = l[:, 16:112, 16:112].reshape(len(l), 12, 8, 12, 8); k, b = (q == 1).mean((2, 4)), (q == 0).mean((2, 4)); return np.where(k >= .5, 1, np.where(b > .99, 0, 9)).reshape(len(l), 144)
def rows(a): f = sorted(glob.glob(f'{BIG}/{RD}/{a}_[0-9][0-9][0-9][0-9].npz')); z = [np.load(q) for q in f]; return np.concatenate([q['f'] for q in z]), np.concatenate([q['p'] for q in z]).astype(np.float32)
def total(X, Y, use, r=None):
    """sums a set of crops brings to a rule: for ink (1) and bare (0) the number, sum and products of its rows, each less its own crop's mean over labelled blocks. r: labels mixed inside each crop (the zero)"""
    u, w = np.unique(use, return_counts=True) if r is None else (np.asarray(use), np.ones(len(use), int)); A = {1: [], 0: []}; K = {1: [], 0: []}          # a crop drawn twice counts twice, but is multiplied once
    for i, q in zip(u, w):
        y = Y[i]; k = y < 2
        if not k.any(): continue
        x = X[i][k].astype(np.float32); x -= x.mean(0); y = y[k] if r is None else r.permutation(y[k])
        for c in (1, 0): e = y == c; A[c].append(x[e]); K[c].append(np.full(int(e.sum()), q, np.float32))
    o = {}
    for c in (1, 0):
        Z, q = (np.concatenate(A[c]), np.concatenate(K[c])) if A[c] else (np.zeros((0, X.shape[2]), np.float32), np.zeros(0, np.float32)); o[c] = (int(q.sum()), (q @ Z).astype(np.float64), half(Z * np.sqrt(q)[:, None]))
    return o
def half(Z):
    """Z'Z by its lower half"""
    if not len(Z): return np.zeros((Z.shape[1],) * 2)
    Q = ssyrk(1., np.asfortranarray(Z.T), trans=0, lower=1).astype(np.float64); return np.tril(Q) + np.tril(Q, -1).T
def times(t, w): return {c: tuple(w * v for v in t[c]) for c in (1, 0)}
def add(*T): return {c: tuple(sum(t[c][j] for t in T) for j in range(3)) for c in (1, 0)}
def solve(t):
    (na, sa, Qa), (nb, sb, Qb) = t[1], t[0]; n = na + nb; m = (sa + sb) / n; s = np.sqrt(np.maximum((np.diag(Qa) + np.diag(Qb)) / n - m * m, 0)) + 1e-6; ma, mb = sa / na, sb / nb; C = .5 * (Qa - na * np.outer(ma, ma)) / (na - 1) + .5 * (Qb - nb * np.outer(mb, mb)) / (nb - 1); C /= np.outer(s, s); C[np.diag_indices(len(s))] += LAM; return cho_solve(cho_factor(C, overwrite_a=True, check_finite=False), (ma - mb) / s) / s
def aucs(S, G):
    """S [crops, 144, arms], G [crops, 144] -> [crops, arms]: share of bare blocks below each ink block of the same crop"""
    o = np.full((len(S), S.shape[2]), np.nan)
    for i in range(len(S)):
        a, b = G[i] == 1, G[i] == 0; na, nb = a.sum(), b.sum()
        if na < 3 or nb < 11: continue
        d = S[i][a][:, None] - S[i][b][None]; o[i] = ((d > 0).mean((0, 1)) + .5 * (d == 0).mean((0, 1)))
    return o
def picked(): D = json.load(open(f'{N}/READ.json')); return np.array(D['real']), D['hosts']          # the test page: which real strokes, how many hosts a side
def look(files, lots=6):
    """the look after a quarter: 38 + 200 other real strokes less the 38, no made crop in it; taught on one half, judged on the other, both ways"""
    R = json.load(open(f'{N}/pool.json')); I, _ = picked(); R = [R[k] for k in I]; X = np.concatenate([np.load(f)['f'] for f in files]); assert len(X) == len(R), (len(X), len(R)); L, J = (blocks(np.load(f'{BIG}/real_{k}.npy')[I]) for k in 'lj'); o = np.array([r['side'] == 'low' for r in R]); g = np.random.default_rng(1936); v = []
    for t in (o, ~o):
        T, G = np.flatnonzero(t), np.flatnonzero(~t); W = []
        for _ in range(lots): k = g.permutation(T); F = total(X, L, k[:FEW]); W += [solve(F), solve(add(F, total(X, L, k[FEW:FEW + MORE])))]
        a = aucs(np.stack([X[i].astype(np.float32) @ np.stack(W, 1).astype(np.float32) for i in G]), J[G]); v.append(a[:, 1::2].mean(1) - a[:, ::2].mean(1))
    return float(np.nanmean(np.concatenate(v)))
class Data:
    def __init__(s):
        R = json.load(open(f'{N}/pool.json')); I, nh = picked(); X, P = rows('real'); R = [R[k] for k in I]; (X, P) = (X[I], P[I]) if RD == 'dry' else (X, P); assert len(X) == len(R), (len(X), len(R)); L, J = (blocks(np.load(f'{BIG}/real_{k}.npy')[I]) for k in 'lj'); s.T, s.J, s.H, s.S = {}, {}, {}, {}
        for q in SD:
            i = np.array([k for k, r in enumerate(R) if r['side'] == q and (r['w'] in OPEN5 or not EVEN)]); w = np.array([f"{R[k]['p']}|{R[k]['i']}" for k in i]); s.T[q] = X[i], L[i], np.array([R[k]['n'] for k in i]), w; s.J[q] = X[i], J[i], P[i], w, np.array([R[k]['w'] for k in i]), np.array([R[k]['open'] for k in i]); p_ = P[i].astype(np.float32); s.S[q] = np.where(p_ >= np.quantile(p_, .9), 1, np.where(p_ <= np.quantile(p_, .6), 0, 9)); h = json.load(open(f'{N}/hosts_{q}.json'))[:nh]; j = np.array([k for k, r in enumerate(h) if r['w'] in OPEN5 or not EVEN]); s.H[q] = {}
            for a in ('twin',) + MADE:
                x, y = rows(f'{a}_{q}')[0][j], blocks(np.load(f'{BIG}/{a}_{q}_l.npy'))[j]; s.H[q][a] = x, y
            if PLANT == 'seam': h_ = len(j) // 2; x, y = s.H[q]['seam']; s.H[q]['both'], s.H[q]['seam'] = (np.concatenate([x[:h_]] * 2), np.concatenate([y[:h_]] * 2)), (np.concatenate([x[h_:2 * h_]] * 2), np.concatenate([y[h_:2 * h_]] * 2))          # two separate halves of the nought's hosts, each twice
            for a in ('both', 'lot', 'nf'): x, y = s.H[q][a]; s.H[q][a + ':bare'] = x, np.where(y == 1, 9, y); s.H[q][a + ':empty'] = s.H[q]['twin'][0], y          # empty: the untouched host under the made stroke's labels
            print(q, 'ink blocks a crop:', {'real': round(float((s.T[q][1] == 1).sum() / len(i)), 1), **{a: round(float((v[1] == 1).sum() / len(j)), 1) for a, v in s.H[q].items()}}, '; bare', {'real': round(float((s.T[q][1] == 0).sum() / len(i)), 1), 'twin': round(float((s.H[q]['twin'][1] == 0).sum() / len(j)), 1)})
def teach(D, q, r, hosts, pool, lots):
    """-> [lots] of (names, weights [1360, arms]). Every arm of made ink and every nought has a QUARTER vote a block (200 crops weigh as 50); '*1' = a full vote, a print"""
    X, L, n, _ = D.T[q]; K = {a: total(*D.H[q][a], hosts) for a in D.H[q]}; Q = {a: times(K[a], W4) for a in K if a != 'twin'}; out = []
    for _ in range(lots):
        few = np.array([i for i in dict.fromkeys(r.permutation(pool))][:FEW]); rest = pool[~np.isin(pool, few)]; more = r.permutation(rest)[:MORE] if len(rest) >= MORE else r.choice(rest, MORE); F, M = total(X, L, few), total(X, L, more); base = add(K['twin'], F)
        B = total(X, np.where(L == 1, 9, L), more); G = total(X, D.S[q], more); S = {'zero': add(K['twin'], total(X, L, few, r)), '38': base, 'real': add(base, M), 'real4': add(base, times(M, W4)), 'real4:bare': add(base, times(B, W4)), **{a: add(base, Q[a]) for a in Q}, 'both*1': add(base, K['both']), 'lot*1': add(base, K['lot']), 'fmov*1': add(base, K['fmov']), 'nf*1': add(base, K['nf']), 'seam*1': add(base, K['seam']), 'self4': add(base, times(G, W4)), 'self*1': add(base, G), 'only real': add(K['twin'], M), **{'only ' + a: add(K['twin'], K[a]) for a in ('both', 'lot', 'nf', 'film', 'seam', 'fmov')}}; out.append((list(S), np.stack([solve(t) for t in S.values()], 1).astype(np.float32)))
    return out
def judge(D, W):
    """W {side taught: lots} -> names, [windows, arms] mean AUC and crops a window, averaged over lots"""
    A, who, Z = [], [], []
    for q, t in (SD, SD[::-1]):
        X, G, P, w, z, _ = D.J[t]; names = W[q][0][0]; a = 0
        for _, V in W[q]: S = np.stack([X[i].astype(np.float32) @ V for i in range(len(X))]); a = a + aucs(S, G) / len(W[q])
        A.append(np.concatenate([a, aucs(P[..., None], G)], 1)); who.append(np.array([f'{t}|{v}' for v in w])); Z.append(z)
    A, who = np.concatenate(A), np.concatenate(who); ok = np.isfinite(A).all(1); u, k = np.unique(who[ok], return_inverse=True); s = np.stack([np.bincount(k, A[ok][:, j], len(u)) for j in range(A.shape[1])], 1); return names + ['net'], u, s, np.bincount(k, minlength=len(u))
def count():
    t0 = time.time(); D = Data(); print({q: (len(D.T[q][0]), 'strokes', len(set(D.T[q][3])), 'windows', len(D.H[q]['twin'][0]), 'hosts') for q in SD}, f'{time.time() - t0:.0f} s', flush=True); r = np.random.default_rng(2412); W = {q: teach(D, q, r, np.arange(len(D.H[q]['twin'][0])), np.arange(len(D.T[q][0])), DRAWS) for q in SD}; names, u, s, c = judge(D, W); full = s.sum(0) / c.sum(); M = marks(D, u); print('FULL', f'{time.time() - t0:.0f} s', flush=True); B = []; g = np.random.default_rng(1224)
    for b in range(REPS):
        w = {}
        for q in SD: ww = D.T[q][3]; uw = np.unique(ww); at = {v: np.flatnonzero(ww == v) for v in uw}; pool = np.concatenate([at[v] for v in g.choice(uw, len(uw))]); nh = len(D.H[q]['twin'][0]); w[q] = teach(D, q, g, g.choice(nh, nh), pool, INNER)
        _, _, s1, c1 = judge(D, w); j = g.choice(len(u), len(u)); B.append(np.stack([s1[j[m[j]]].sum(0) / max(c1[j[m[j]]].sum(), 1) for m in M.values()]))
        if b % 10 == 9: print('repeat', b + 1, f'{time.time() - t0:.0f} s', flush=True)
    B = np.array(B); P = B[:, 1:]; B = B[:, 0]; np.savez(f'{N}/count_{RD}{"_even" if EVEN else ""}{"_plant_" + PLANT if PLANT else ""}.npz', names=np.array(names), full=full, B=B, parts=P, part=np.array(list(M)[1:]), masks=np.array(list(M.values())), windows=u, sums=s, crops=c); say(names, full, B, u, s, c); apart(names, M, P, s, c); print('COUNT3 DONE', f'{time.time() - t0:.0f} s')
def marks(D, u):
    """which window sides belong to a part of the judges (prints only)"""
    w, o = {}, {}
    for t in SD:
        for v, z, a in zip(D.J[t][3], D.J[t][4], D.J[t][5]): w[f'{t}|{v}'] = z; o[f'{t}|{v}'] = a
    h = np.array([w[v] in OPEN5 for v in u]); n = np.array([not o[v] for v in u]); t = np.array([v.startswith('low') for v in u]); return {'all': np.ones(len(u), bool), 'open half': h, 'shut half': ~h, 'new to INKPHYSICS': n, 'judged low': t, 'judged high': ~t}
def apart(names, M, P, s, c):
    k = {n: i for i, n in enumerate(names)}; f = student.ppf(.975, len(P) - 1); print('APART (prints, 95)')
    for j, (n, m) in enumerate(list(M.items())[1:]):
        if m.sum() < 5: print(f'  {n}: {int(m.sum())} window sides, too few'); continue
        v = s[m].sum(0) / c[m].sum(); print(f'  {n}, {int(m.sum())} window sides: ' + '; '.join(f'{a} less {b} {v[k[a]] - v[k[b]]:+.4f} +- {f * (P[:, j, k[a]] - P[:, j, k[b]]).std(ddof=1):.4f}' for a, b in (('real', '38'), ('real4', '38'), ('both', '38'), ('both', 'fmov'), ('both', 'film'), ('lot', '38'), ('nf', '38'))))
def say(names, full, B, u, s, c):
    k = {n: i for i, n in enumerate(names)}; f = student.ppf(np.array([.975, .995]), len(B) - 1); print('READS:', {n: round(float(full[i]), 4) for n, i in k.items()}, f'on {len(u)} window sides, {int(c.sum())} crops')
    def w(t, a, b=None, half=None): v = full[k[a]] - (full[k[b]] if b else half); x = B[:, k[a]] - (B[:, k[b]] if b else half); e = x.std(ddof=1); print(f'  {t:58s} {v:+.4f}  error {e:.4f}  95 [{v - f[0] * e:+.4f}, {v + f[0] * e:+.4f}]  99 [{v - f[1] * e:+.4f}, {v + f[1] * e:+.4f}]'); return v, v - f[0] * e, v + f[0] * e, v - f[1] * e, v + f[1] * e
    z = w('ZERO: the 38 with mixed labels, less .5', 'zero', half=.5); y = w('YARDSTICK: 200 other real strokes, full vote, less 38', 'real', '38'); w('  38 less the net alone', '38', 'net'); w('  real less the net alone', 'real', 'net'); o = z[1] <= 0 <= z[2]; blind = not o or y[1] <= 0; V = {}; F = {}
    def arm(a, t):
        print(t.upper()); e = [w('less 38 alone', a, '38'), w('less its own bare papyrus', a, a + ':bare'), w('less the seam (other bare papyrus set in, no ink)', a, 'seam')]
        if a != 'real4': e.append(w('less untouched papyrus under the same labels', a, a + ':empty'))
        V[a] = 'TEACHES' if all(q[3] > 0 for q in e) else 'HARMS' if e[0][4] < 0 and e[2][4] < 0 else 'NOT SHOWN'; return e
    def first(a): e = [w('less the same film, loosening moved 9 px', a, 'fmov'), w('less the film alone', a, 'film')]; return e
    r4 = arm('real4', 'the same seat, filled with 200 real strokes (quarter vote)'); r1 = first('real4'); F['real4'] = r4[0][1] > 0 and all(q[1] > 0 for q in r1); b4 = arm('both', 'film + right loosening, full dose (quarter vote)'); b1 = first('both'); F['both'] = b4[0][1] > 0 and all(q[1] > 0 for q in b1); l4 = arm('lot', 'the mixture: film + right loosening or smooth patches by lot, dose from a third to full (quarter vote)'); n4 = arm('nf', 'smooth patches (INKPHYSICS, INK_NOFINE), full dose (quarter vote)'); w('  film + right loosening less 200 real strokes in the same seat (print)', 'both', 'real4')
    print('PRINTS'); [w(t, a, b) for t, a, b in (("NO LABEL: the net's own loudest tenth as ink, less 38", 'self4', '38'), ('  the same at full vote, less 38', 'self*1', '38'), ('  film + right loosening less that', 'both', 'self4'), ('  the mixture less that', 'lot', 'self4'), ('  smooth patches less that', 'nf', 'self4'), ('film alone less 38', 'film', '38'), ('film + moved loosening less 38', 'fmov', '38'), ('the seam less 38', 'seam', '38'), ('full vote: the seam less 38', 'seam*1', '38'), ('full vote: film + loosening less 38', 'both*1', '38'), ('full vote: the mixture less 38', 'lot*1', '38'), ('full vote: smooth patches less 38', 'nf*1', '38'), ('smooth patches less film + right loosening', 'nf', 'both'), ('smooth patches less film + moved loosening', 'nf', 'fmov'), ('full vote: film + loosening less the same moved', 'both*1', 'fmov*1'), ('NO REAL STROKE AT ALL: film + loosening less film moved', 'only both', 'only fmov'), ('NO REAL STROKE AT ALL: film + loosening less the seam', 'only both', 'only seam'), ('NO REAL STROKE AT ALL: film + loosening less 200 real', 'only both', 'only real'))]; print('  NO REAL STROKE AT ALL, reads:', {n[5:]: round(float(full[i]), 4) for n, i in k.items() if n.startswith('only ')})
    print('ZERO', 'HOLDS' if o else 'IS OFF: NO WORD'); print('YARDSTICK', 'SEES at 99' if y[3] > 0 else 'SEES DULLY, at 95 only' if y[1] > 0 else 'BLIND: NO WORD'); print('THE SEAT, filled with real strokes: first question', 'WOULD PASS' if F['real4'] else "WOULDN'T PASS: a NOT SHOWN of the first question says nothing against made ink", '; word', V['real4'], '' if V['real4'] == 'TEACHES' else ': a NOT SHOWN of the words says nothing against made ink')
    print('FIRST QUESTION, at 95:', 'NO WORD' if blind else 'THE LOOSENING UNDER THE FILM TEACHES' if F['both'] else f'NOT SHOWN; open stays a gain over the moved one of up to {max(b1[0][2], 0):.4f}')
    for a, e in (('both', b4), ('lot', l4), ('nf', n4)): print('VERDICT', a + ':', 'NO WORD' if blind else V[a] + (f'; open stays a gain over the 38 of up to {max(e[0][4], 0):.4f}' if V[a] == 'NOT SHOWN' else ''))
if __name__ == '__main__': count()
