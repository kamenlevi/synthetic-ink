"""teach.py (lab ownink): DOES MADE INK TEACH, AND FROM HOW MANY STROKES? A small net learns ink against bare papyrus on side 'learn' from N strokes only, and is judged on REAL strokes in place on side 'judge' (other strokes, other windows, other scan heights).
  teach.py cut ARM WAY STROKES SEED N       ARM made: N made crops with their N twins | place: the same strokes, N views in their own place, and N bare crops of the same windows -> T9 OWNINK/teach/
  teach.py judge N SEED                     N crops of real strokes of 'judge' (REAL and BANK windows), once for all arms
  teach.py learn NAME[,NAME] OUT SEED [STEPS]   names by comma are mixed half and half -> OUT.json
WORD: AUC of blocks of 8 px, ink (half ink or more) against bare papyrus in the same crop, mean over crops, error by crops. .50 = learned nothing. A small net's word, not the winner's."""
import os, sys, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np; import own as O, found as F; from own import T, Z, W, inner
D = 'DISK/Prizes/OWNINK/teach'
side = lambda s: json.load(open(f'{O.H}/sides.json'))[s]
def label(w, y, x, only): b = w.b[y:y + T, x:x + T].copy(); l = w.lab[y:y + T, x:x + T]; b[(b == 1) & ~np.isin(l, only)] = 255; return b
def keep(f, V, L): np.save(f + '.tmp.npy', V); os.replace(f + '.tmp.npy', f + '.npy'); np.save(f + '_l.npy', L)
def cut(arm, way, strokes, seed, n):
    import maker as M; os.makedirs(D, exist_ok=True); t = time.time(); r = np.random.default_rng([seed, 5]); S = M.Side(side('learn'), strokes, seed); V, L = np.zeros((2 * n, Z, T, T), np.uint8), np.zeros((2 * n, T, T), np.uint8)
    for i in range(n):
        if arm == 'made': q = M.make(S, way, 5 * 10 ** 6 + i, seed); V[2 * i], L[2 * i], V[2 * i + 1], L[2 * i + 1] = q['ink'], np.where((q['lab'] == 0) & (q['a'] < 1), 2, q['lab']), q['twin'], np.where((q['labt'] == 0) & (q['a'] < 1), 2, q['labt']); continue          # 2 = bare papyrus of the new ground
        at = None
        while at is None: p = S.P[min(int(np.searchsorted(S.cum, r.random())), len(S.P) - 1)]; at = O.view(p, r)
        V[2 * i], L[2 * i] = p.w.cut(*at), label(p.w, *at, [q.k for q in S.P if q.w is p.w]); V[2 * i + 1] = M.real(None, r, False, S.bank)[0]
    keep(f'{D}/{arm}_{way}_{strokes}_{seed}', V, L); print(arm, way, strokes, seed, n, f'pairs from {len(S.P)} strokes, {S.n.sum() * 9.362e-4 ** 2:.2f} cm2, {len(S.bank)} windows, {time.time() - t:.0f} s CUT DONE')
def judge(n, seed):
    import maker as M; os.makedirs(D, exist_ok=True); J = side('judge'); r = np.random.default_rng([seed, 6]); w = [O.Win(*q) for q in J['real'] + J['bank'][:12]]; P = [p for q in w for p in O.pieces(q)]; V, L = np.zeros((n, Z, T, T), np.uint8), np.zeros((n, T, T), np.uint8); i = 0
    while i < n:
        p = P[int(r.integers(len(P)))]; at = O.view(p, r)
        if at is None: continue
        l = p.w.b[at[0]:at[0] + T, at[1]:at[1] + T]
        if (inner(l) == 0).sum() < 1500: continue
        V[i], L[i] = p.w.cut(*at), l; i += 1
    keep(f'{D}/judge', V, L); print('judge', n, 'crops of', len(P), 'strokes CUT DONE')
def blocks(l, own=False): l = np.where(l == 2, 255 if own else 0, l); q = inner(l).reshape(len(l), 12, 8, 12, 8); k = (q == 1).mean((2, 4)); b = (q == 0).mean((2, 4)); return np.where(k >= .5, 1, np.where(b > .99, 0, 255))
def learn(names, out, seed, steps=300):
    import torch; torch.set_num_threads(1); torch.manual_seed(seed); r = np.random.default_rng([seed, 7]); names = names.split(','); V = [np.load(f'{D}/{q}.npy', mmap_mode='r') for q in names]; Y = [blocks(np.load(f'{D}/{q}_l.npy')) for q in names]; N = F.net(); o = torch.optim.AdamW(N.parameters(), 3e-3, weight_decay=.05); s = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, steps); x_ = lambda v: torch.from_numpy(np.ascontiguousarray(inner(v))).float().sub_(90).div_(40); say = []
    for i in range(steps):
        k = i % len(V); j = r.choice(len(V[k]) // 2, 8, replace=False); j = np.sort(np.r_[2 * j, 2 * j + 1]); g = int(r.integers(8)); x, y = np.array(V[k][j]), Y[k][j]; x, y = np.rot90(x, g % 4, (2, 3)), np.rot90(y, g % 4, (1, 2)); x, y = (x[..., ::-1], y[..., ::-1]) if g > 3 else (x, y); z = N(x_(x))[:, 0]; y = torch.from_numpy(y.copy()); m0, m1 = y == 0, y == 1; b = torch.nn.functional.softplus; l = .5 * b(z[m0]).mean() + .5 * b(-z[m1]).mean(); o.zero_grad(); l.backward(); o.step(); s.step(); say.append(float(l.detach()))
    N.eval(); J, G = np.load(f'{D}/judge.npy', mmap_mode='r'), blocks(np.load(f'{D}/judge_l.npy'))
    with torch.no_grad(): A = np.concatenate([N(x_(np.array(J[i:i + 16])))[:, 0].numpy() for i in range(0, len(J), 16)])
    a = np.array([F.auc(p[g == 1], p[g == 0]) for p, g in zip(A, G) if (g == 1).sum() > 2 and (g == 0).sum() > 10]); R = dict(names=names, seed=seed, auc=round(float(a.mean()), 4), error=round(float(a.std() / len(a) ** .5), 4), crops=len(a), loss=round(float(np.mean(say[-50:])), 3), core_seconds=round(time.process_time())); json.dump(R, open(out + '.json', 'w')); np.save(out + '_a.npy', a); print('TAUGHT', R)
if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'cut': cut(a[2], a[3], int(a[4]), int(a[5]), int(a[6]))
    elif a[1] == 'judge': judge(int(a[2]), int(a[3]))
    else: learn(a[2], a[3], int(a[4]), int(a[5]) if len(a) > 5 else 300)
