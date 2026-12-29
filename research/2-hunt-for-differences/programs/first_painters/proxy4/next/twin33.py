"""Painted twins of real letters on the 33 selection windows, for D1 and D6 (PLAN_TEACHING_PAINTER, the judge (56)). Windows: cg5.Pack(.., 'inner'), which leaves out the three that touch reserve segments; letters of PHerc0139 and PHerc0814 only (what A's painters may paint). Painter 1 - f paints fold f, as in A. Same routine as A's deltas (paintlib), full precision.
Per letter two pairs (with ink / without ink, same noise): OWN = at the letter's own place, the letter hidden; HOST = on blank papyrus by A's spot rule (items4.place), base strength. Values inside the halo are stored, nothing is measured or printed but names and times.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import numpy as np, a3data as A, items3, items4; cg5 = items3.cg5
CK = {0: '8321921d450ff9275407e2dca16fb3a2', 1: '4f52a6c3cd9e84e19363570fa2869e83'}; CAP = 110; SEED = 20261221; SEED0 = 190_000_000; BS = 4
def items(pack, out, folds, cap):
    R = []
    for f in folds:
        P = cg5.Pack(pack, f, 'inner'); ok = np.ones(P.N, bool); n = 0
        for b, bn in enumerate(cg5.BINS):
            L = [int(j) for j in P.by[bn] if P.w[int(P.comps[j, 0])]['sample'] in items4.SC]; L = [L[k] for k in np.random.default_rng([SEED, f, b]).permutation(len(L))]; got = 0
            for j in L:
                if got == cap: break
                r = np.random.default_rng([SEED, f, b, j]); x = next((x for x in (items4.place(P, j, ok, r) for _ in range(3)) if x), None)
                if x: R.append((f, b, *x)); got += 1
            print(f'fold {f} {bn}: {len(L)} letters, {got} with a twin', flush=True); n += got
    I = np.array(R, np.int32); os.makedirs(out, exist_ok=True); np.savez(f'{out}/TWINS.npz', items=I, seeds=SEED0 + np.arange(len(I)), cols=np.array(['fold'] + items4.COLS[:1] + items4.COLS[2:]), code=A.md5f(os.path.abspath(__file__))); print('twins', len(I), A.md5f(f'{out}/TWINS.npz'))
def crop(P, r):
    """-> K, M, teacher field of the letter (inside M), crop of the letter, crop of the host"""
    f, b, j, w, y, x, h, hy, hx, ni, nh = map(int, r); K, M, src = items3.outline(P, (b, 0, j, w, y, x, h, hy, hx, ni, nh)); assert K.sum() == ni and M.sum() == nh, 'letter or halo differs from the list'; return K, M, src, (w, (slice(y, y + 160), slice(x, x + 160))), (h, (slice(hy, hy + 160), slice(hx, hx + 160)))
def jobs(P, r, s):
    K, M, src, own, host = crop(P, r); J = []
    for w, b in (own, host): T = cg5.clean_t(P.t[w][b]); T0 = np.where(M, 0, T).astype(np.uint8); J.append((np.asarray(P.sv[w][(slice(None),) + b]), M, T0, np.maximum(T0, src), P.pap[w][b], int(s)))
    return J
def paint(a, folds):
    import paintlib as PL; z = np.load(f'{a.out}/TWINS.npz'); I, S = z['items'], z['seeds']; t0 = time.time(); assert a.dry or a.steps == PL.STEPS
    for f in folds:
        fp = f'{a.out}/TWIN_f{f}.npz'; m = 1 - f
        if os.path.exists(fp): print('done already', fp); continue
        ck = (a.ckpt0, a.ckpt1)[m]; assert a.dry or A.md5f(ck) == CK[m], 'REFUSED: another painter'; net, k = PL.load(ck, m, a.device); P = cg5.Pack(a.pack, f, 'inner'); assert not set(k['cfg']['wins']) & set(P.names), 'REFUSED: the painter was trained on one of these windows'; q = np.flatnonzero(I[:, 0] == f); J = [j for i in q for j in jobs(P, I[i], S[i])]; out = []
        for s in range(0, len(J), BS): out += PL.delta(net, J[s:s + BS], a.device, a.steps); (s // BS) % 25 or print(f'fold {f}: {s} of {len(J)}, {time.time() - t0:.0f} s', flush=True)
        c = lambda kind, p: np.concatenate([out[i][p] for i in range(kind, len(out), 2)], 1).astype(np.float32); np.savez(fp[:-4] + '.tmp.npz', at=q, off=np.cumsum([0] + [int(I[i, -1]) for i in q]), own_ink=c(0, 0), own_none=c(0, 1), host_ink=c(1, 0), host_none=c(1, 1), meta=json.dumps(dict(painter=m, ckpt=A.md5f(ck), steps=a.steps, device=a.device, dry=a.dry, twins=A.md5f(f'{a.out}/TWINS.npz'), code=A.md5f(os.path.abspath(__file__)), w=net.w))); os.replace(fp[:-4] + '.tmp.npz', fp); print(f'PAINTED fold {f}: {len(q)} letters, {time.time() - t0:.0f} s, {A.md5f(fp)}', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['items', 'paint']); p.add_argument('pack'); p.add_argument('out'); p.add_argument('ckpt0', nargs='?'); p.add_argument('ckpt1', nargs='?'); p.add_argument('--cap', type=int, default=CAP); p.add_argument('--folds', default='0,1'); p.add_argument('--steps', type=int, default=16); p.add_argument('--device', default='cpu'); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); F = [int(x) for x in a.folds.split(',')]; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'
    items(a.pack, a.out, F, a.cap) if a.cmd == 'items' else paint(a, F)
