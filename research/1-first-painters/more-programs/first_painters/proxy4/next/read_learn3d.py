"""
  seal WEIGHTS SEAL.json ARM(S|XS)         md5s of the 12 painted readers, once (4 seeds in 0B, 1A, 1B); refuses missing, dry, short or mixed runs
  read PACK SPLIT3 INKROOT WEIGHTS SEAL.json RESULT.json --device D [--go FILE] [--n 320] [--dry]
JUDGES: 0814 at .068 = BOTH directions, cell 1B on 1A's held-out 0814 paint and cell 1A on 1B's, pooled (the test rules, POWER_LEARN3D_B); 0139 at .170 = cell 0B on 0A's held-out 0139 paint. New draw 7878, 320 place-free crops, no window or place in common (asserted).
GAIN = AUC in a painted crop minus AUC of the same crop without paint; gate4.add, 95 %, places and seeds. PER SCROLL, the gate's bars: LEARNED if the lower end is above +.05; TOO HARD if the mean is under +.05 or the range takes in 0; else OPEN. A pass opens that scroll's paint only.
MEMORY: own unpainted spots against their labels, beside the same for the held-out spots. No bar: it cannot fake a pass, only cause a false TOO HARD. Own gain is never learning.
WORDS, fixed: 0814 TOO HARD = 'too faint for the 3D reader' ONLY if 0139 is LEARNED here and 0814's own-spot memory is within .05 of chance in BOTH directions; else 'not learned; the 3D setup or memory may be in the way'. LEARNED = 'learnable by the 3D reader', never 'teaches it real ink'."""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, learn3d as L3; T3 = L3.T3; G, A = T3.G, T3.A; JUDGE = {'PHerc0814': ((('1B', '1A'), ('1A', '1B')), .068), 'PHerc0139': ((('0B', '0A'),), .170)}
def stop(x): sys.exit('REFUSED: ' + x)
def want(arm): return [f'T3__{arm}__{c}__s{s}' for c in L3.SEEDS for s in L3.SEEDS[c]]
def seal(w, out, arm):
    arm in ('S', 'XS') or stop('arm'); os.path.exists(out) and stop('a seal exists'); R, one = {}, set()
    for n in want(arm):
        f = f'{w}/{n}'; os.path.exists(f + '.json') and os.path.exists(f + '.pt') or stop(f'{n} is missing'); J = json.load(open(f + '.json')); (f"T3__{J['arm']}__{J['cell']}__s{J['seed']}", J['net']) == (n, T3.NET) and A.md5f(f + '.pt') == J['weights'] and J['code'] == T3.code() or stop(f'{n}: record, weights or code differ'); R[n] = J['weights']; one.add(json.dumps([J['split'], J['steps'], J['dry'], J['device'], J['gpu'], J['torch'], J['precision']], sort_keys=True))
    len(one) == 1 or stop('runs differ in split, length, card, torch or precision'); q = json.loads(one.pop()); json.dump(dict(arm=arm, weights=R, split=q[0], steps=q[1], dry=q[2], gpu=q[4]), open(out, 'w'), indent=1); print('LIST_ec5', len(R), A.md5f(out), 'DRY' if q[2] else '')
def crops(a, px, a2, d, sc, sp):
    D, TU, W, src, ink = G.world(a.pack, px, a2, d, a.split, a.ink, sp, 1); ink.plain_by = [b[[ink.sc[i] == sc for i in b]] for b in ink.plain_by]; all(len(b) for b in ink.plain_by) or stop('a class is empty'); abs(ink.V['S'][sc]['t'] - JUDGE[sc][1]) < .001 or stop('other strength'); q = G.pool('S', a2, px, D, TU, W, 1, ink, src); L = [q.one(np.random.default_rng([7878, A.CELLS.index(d), j])) for j in range(a.n)]; return L, np.array([D.seg[x[3][0]] for x in L])
def read(a):
    Z = json.load(open(a.seal)); os.path.exists(a.result) and stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); a.dry or Z['steps'] == T3.STEPS and not Z['dry'] or stop('a dry or short set'); A.md5f(a.split) == Z['split'] or stop('other split'); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); import torch; torch.set_num_threads(4); cv2.setNumThreads(1); sp = json.load(open(a.split)); O, M = {}, {}
    word = lambda v: 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}3D READER ON OUR PAINT, arm {Z['arm']}, 4 seeds a cell, {Z['gpu']}. Painted crops, not a result on real ink; 95 %, places and seeds.")
    ln = lambda v: f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'
    for sc, (ways, t) in JUDGE.items():
        hs, gs, M[sc] = [], [], []
        for c, d in ways:
            (own, go_), (held, gh) = crops(a, px, a2, c, sc, sp), crops(a, px, a2, d, sc, sp); set(go_) & set(gh) and stop('a place on both sides'); h, o, mo, mh = [], [], [], []
            for s in L3.SEEDS[c]:
                n = f"T3__{Z['arm']}__{c}__s{s}"; A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); au = lambda L, k: np.array([G.auc(x, q[1]) for x, q in zip(np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in L[b:b + 8]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 8)]), L)])
                with torch.no_grad(): b = au(held, 2); h.append(au(held, 0) - b); mh.append(b - .5); b = au(own, 2); o.append(au(own, 0) - b); mo.append(b - .5)
            f = lambda x, g: G.add([np.stack(x)], [g]); M[sc].append(f(mo, go_)[0]); hs.append(np.stack(h)); gs.append(gh)
            print(f'  {sc} at {t:.3f}, cell {c} on {d}, {len(set(gh))} places: held-out gain {ln(f(h, gh))} | own letters {ln(f(o, go_))} (not learning) | memory .50 {ln(f(mo, go_))}, held-out spots .50 {ln(f(mh, gh))} | each seed {np.stack(h).mean(1).round(3).tolist()}', flush=True)
        len(gs) < 2 or not set(gs[0]) & set(gs[1]) or stop('the two directions share a place'); v = G.add(hs, gs); O[sc] = [*v, word(v), M[sc]]; print(f'DECIDES {sc}: {ln(v)} {word(v)}', flush=True)
    w = O['PHerc0814'][2]; print('0814:', {'LEARNED': 'LEARNED, learnable by the 3D reader; opens 0814 paint only', 'OPEN': 'OPEN, no pass'}.get(w) or ('TOO HARD: too faint for the 3D reader' if O['PHerc0139'][2] == 'LEARNED' and max(map(abs, M['PHerc0814'])) <= .05 else 'NOT LEARNED; the 3D setup or memory may be in the way')); print('0139:', {'LEARNED': 'LEARNED, learnable by the 3D reader; opens 0139 paint only'}.get(O['PHerc0139'][2], 'no pass: ' + O['PHerc0139'][2])); json.dump(dict(O, arm=Z['arm'], seal=A.md5f(a.seal), reader=A.md5f(os.path.abspath(__file__))), open(a.result, 'w'), indent=1, default=float)
if __name__ == '__main__':
    if sys.argv[1:2] == ['seal']: seal(*sys.argv[2:5])
    else: p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['read']); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'weights', 'seal', 'result')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); read(p.parse_args())
