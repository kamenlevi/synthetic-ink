"""STAGE 0, the 3D bench proves itself (PLAN_POD0211_R1.md, the test rules), read ONCE. Painted crops of public training halves, never a result on real ink; no real letter is scored.
  seal WEIGHTS SEAL.json                                   md5s of the 4 quarter-strength readers (XQ 1A 121, 122; 1B 131, 132), once
  read PACK SPLIT3 INKROOT WQ SEALQ WX L3_SEAL RESULT.json --device D [--go FILE] [--n 320] [--dry]
SAME draw (7878), crops, places, bars and words as read_learn3d.py 0f2969ff, its own crops(); 0814, 1B on 1A's side and 1A on 1B's, pooled; gate4.add, 95 %, places and seeds.
  QUARTER  quarter-strength readers on quarter-strength paint (.017): expected TOO HARD TO LEARN
  FULL     today's readers with the same seed numbers on full paint (.068), the same crops
  DOSE     FULL - QUARTER, paired by crop and seed: lower end above 0
BESIDE, report-only: quarter readers on full paint, full readers on quarter paint."""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, learn3q as Q, read_learn3d as RL; T3, G, A = Q.T3, Q.G, Q.A; stop = RL.stop; SC = 'PHerc0814'; WAYS = (('1B', '1A'), ('1A', '1B'))
def names(arm): return [f'T3__{arm}__{c}__s{s}' for c in Q.SEEDS for s in Q.SEEDS[c]]
def seal(w, out):
    os.path.exists(out) and stop('a seal exists'); R, one = {}, set()
    for n in names('XQ'):
        f = f'{w}/{n}'; os.path.exists(f + '.json') and os.path.exists(f + '.pt') or stop(f'{n} is missing'); J = json.load(open(f + '.json')); (f"T3__{J['arm']}__{J['cell']}__s{J['seed']}", J['net']) == (n, T3.NET) and A.md5f(f + '.pt') == J['weights'] and J['code'] == T3.code() or stop(f'{n}: record, weights or code differ'); R[n] = J['weights']; one.add(json.dumps([J['split'], J['steps'], J['dry'], J['device'], J['gpu'], J['torch'], J['precision']], sort_keys=True))
    len(one) == 1 or stop('runs differ in split, length, card, torch or precision'); q = json.loads(one.pop()); json.dump(dict(arm='XQ', weights=R, split=q[0], steps=q[1], dry=q[2], gpu=q[4]), open(out, 'w'), indent=1); print('LIST_ec5', len(R), A.md5f(out), 'DRY' if q[2] else '')
def lines(H_, g):
    """H_[who][direction] = (seeds, crops) gains; g[direction] = places"""
    w = lambda v: 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'; ln = lambda v: f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'; O = {k: G.add(H_[k], g) for k in H_}; O['dose'] = G.add([a - b for a, b in zip(H_['full'], H_['quarter'])], g); O = {k: [float(v[0]), float(v[1])] for k, v in O.items()}
    print(f"  QUARTER strength (.017): {ln(O['quarter'])} {w(O['quarter'])} | each seed {[x.mean(1).round(3).tolist() for x in H_['quarter']]}\n  FULL strength (.068), same seeds and crops: {ln(O['full'])} {w(O['full'])} | each seed {[x.mean(1).round(3).tolist() for x in H_['full']]}\n  DOSE, full - quarter: {ln(O['dose'])} {'ABOVE 0' if O['dose'][0] - O['dose'][1] > 0 else 'NOT ABOVE 0'}"); [print(f'  report-only, {t}: {ln(O[k])}') for k, t in (('q_on_full', 'quarter readers on full paint'), ('f_on_quarter', 'full readers on quarter paint')) if k in O]
    ok = w(O['quarter']).startswith('TOO') and O['dose'][0] - O['dose'][1] > 0; word = 'AS EXPECTED: TOO HARD at a quarter, dose line above 0 (with lab bench\'s re-read of L3_READ the 3D bench is proven)' if ok else 'NOT AS EXPECTED: no 0211 version is read; the test is audited first, both ways'; print('  WORD:', word); return O | dict(words={k: w(O[k]) for k in ('quarter', 'full')}, word=word)
def read(a):
    os.path.exists(a.result) and stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); Z = {'XQ': json.load(open(a.sealq)), 'XS': json.load(open(a.sealx))}; W = {'XQ': a.wq, 'XS': a.wx}; all(a.dry or z['steps'] == T3.STEPS and not z['dry'] for z in Z.values()) or stop('a dry or short set'); all(A.md5f(a.split) == z['split'] for z in Z.values()) or stop('other split'); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); import torch; torch.set_num_threads(4); cv2.setNumThreads(1); sp = json.load(open(a.split)); H_ = {k: [] for k in ('quarter', 'full', 'q_on_full', 'f_on_quarter')}; g = []
    for c, d in WAYS:
        K = {}
        for k in (1., .25): G.STRONG = k; K[k] = RL.crops(a, px, a2, d, SC, sp)
        G.STRONG = .25; F, B = K[1.][0], K[.25][0]; (K[1.][1] == K[.25][1]).all() and all((x[1] == y[1]).all() and (x[2] == y[2]).all() for x, y in zip(F, B)) or stop('full and quarter crops are not the same places, labels and papyrus'); g.append(K[1.][1]); E = {k: [] for k in H_}
        for s in Q.SEEDS[c]:
            for arm in ('XQ', 'XS'):
                n = f'T3__{arm}__{c}__s{s}'; A.md5f(f'{W[arm]}/{n}.pt') == Z[arm]['weights'][n] or stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{W[arm]}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); au = lambda L, k: np.array([G.auc(x, q[1]) for x, q in zip(np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in L[b:b + 8]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 8)]), L)])
                with torch.no_grad(): b = au(F, 2); f, q = au(F, 0) - b, au(B, 0) - b
                E['q_on_full' if arm == 'XQ' else 'full'].append(f); E['quarter' if arm == 'XQ' else 'f_on_quarter'].append(q)
        [H_[k].append(np.stack(E[k])) for k in H_]; print(f'{c} on {d}: {len(F)} crops, {len(set(g[-1]))} places, read', flush=True)
    set(g[0]) & set(g[1]) and stop('the two directions share a place'); print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}STAGE 0, THE 3D BENCH PROVES ITSELF. 0814 paint, 2 seeds a cell. Painted crops, not a result on real ink; 95 %, places and seeds."); O = lines(H_, g); json.dump(O | dict(seal=[A.md5f(a.sealq), A.md5f(a.sealx)], reader=A.md5f(os.path.abspath(__file__)), dry=a.dry), open(a.result, 'w'), indent=1); np.savez(a.result[:-5] + '_crops.npz', g0=g[0], g1=g[1], **{f'{k}_{i}': H_[k][i] for k in H_ for i in (0, 1)})
if __name__ == '__main__':
    if sys.argv[1:2] == ['seal']: seal(*sys.argv[2:4])
    else: p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['read']); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'wq', 'sealq', 'wx', 'sealx', 'result')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); read(p.parse_args())
