"""
  CUE      inside K + 8 px the painted change's values are permuted among those px, layer by layer (one permutation a layer), then the layer's mean is subtracted; outside, the change stays as painted; then added, rounded and clipped by the recipe itself (Ink.crop). DECIDES
  PATTERN  the same without the permutation. Report-only: it can partly read the shape of ink
  PAINT    the painted crops again, only to show that these ARE the crops of L3_READ.json (must give its value to 1e-6, else refused); no new reading
RULE ((83)): CUE gain at least half of the paint's own gain in L3_READ.json -> 'LEARNS THE CUE, NOT ONLY THE INK', (85) 1.3 fails. Else 'cue-only under half'. Range printed; if it takes in the half, that is said.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, read_learn3d as RL; L3, T3, G, A = RL.L3, RL.T3, RL.G, RL.A; SC, MPX, WAYS = 'PHerc0814', 8, RL.JUDGE['PHerc0814'][0]; use0 = G.Ink.use; KIND = ['PAINT']
def change(e, K, M, kind, g):
    """e (17, px of M) -> the cue's change, same px"""
    e = np.array(e, np.float32); z = (cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) <= MPX)[M]; v = e[:, z]
    if kind == 'CUE': v = np.stack([q[g.permutation(v.shape[1])] for q in v])
    e[:, z] = v - v.mean(1, keepdims=True); return e
def use(s, r, mix, cm):
    i, e, k, f = use0(s, r, mix, cm)
    if KIND[0] != 'PAINT': K, M = (np.unpackbits(q[i]).reshape(160, 160).astype(bool) for q in (s.K, s.M)); e = change(e, K, M, KIND[0], np.random.default_rng([2721, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)]))
    return i, e, k, f
G.Ink.use = use
def main(a):
    Z = json.load(open(a.seal)); own = json.load(open(a.l3)); os.path.exists(a.result) and RL.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or RL.stop('no gpuq grant'); a.dry or (A.md5f(a.seal) == own['seal'] and own['reader'] == A.md5f(f'{H}/read_learn3d.py') and not Z['dry']) or RL.stop('other seal or reader than L3_READ'); A.md5f(a.split) == Z['split'] or RL.stop('other split'); cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); import torch; torch.set_num_threads(4); cv2.setNumThreads(1); sp = json.load(open(a.split)); V = {k: [] for k in ('PAINT', 'CUE', 'PATTERN')}; GP = []; ADD = []
    for c, d in WAYS:
        L = {}
        for k in V: KIND[0] = k; L[k], g = RL.crops(a, px, a2, d, SC, sp)
        KIND[0] = 'PAINT'; P = L['PAINT']
        for k in ('CUE', 'PATTERN'): all(np.array_equal(p[1], q[1]) and np.array_equal(p[2], q[2]) and p[3] == q[3] for p, q in zip(P, L[k])) or RL.stop('not the same crops'); any(not np.array_equal(p[0], q[0]) for p, q in zip(P, L[k])) or RL.stop('nothing changed')
        ADD.append({k: [float(np.mean([(q[0] - q[2])[:, q[1] == 1].mean() for q in L[k]])), float(np.mean([np.abs(q[0] - q[2])[:, q[1] == 1].mean() for q in L[k]]))] for k in V}); GP.append(g); R = {k: [] for k in V}
        for s in L3.SEEDS[c]:
            n = f"T3__{Z['arm']}__{c}__s{s}"; A.md5f(f'{a.weights}/{n}.pt') == Z['weights'][n] or RL.stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); au = lambda Q, k: np.array([G.auc(x, q[1]) for x, q in zip(np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in Q[b:b + 8]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(Q), 8)]), Q)])
            with torch.no_grad(): b = au(P, 2); [R[k].append(au(L[k], 0) - b) for k in V]
            print(f'{c} s{s} read', flush=True)
        for k in V: V[k].append(np.stack(R[k]))
    v = {k: G.add(V[k], GP) for k in V}; ref = own[SC][0]; a.dry or abs(v['PAINT'][0] - ref) < 1e-6 or RL.stop(f"not L3_READ's crops: {v['PAINT'][0]:.6f} against {ref:.6f}"); ref = v['PAINT'][0] if a.dry else ref; ln = lambda q: f'{q[0]:+.3f} [{q[0] - q[1]:+.3f}, {q[0] + q[1]:+.3f}]'; c = v['CUE']; bad = c[0] >= ref / 2
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}CUE-ONLY LINE OF TODAY'S PAINT, 0814 at .068, 8 XS readers of the 3D test, 1B on 1A and 1A on 1B pooled, 95 %, places and seeds. Painted crops, not a result on real ink.\n  the paint's own gain (L3_READ, reproduced here): {ln(v['PAINT'])}\n  DECIDES cue only, values shuffled inside K + 8 px, strength 0: {ln(c)}, {c[0] / ref:.0%} of it; half is {ref / 2:.3f}: {'LEARNS THE CUE, NOT ONLY THE INK: (85) 1.3 fails' if bad else 'cue-only under half'}{'; the range takes in the half' if abs(c[0] - ref / 2) <= c[1] else ''}\n  report-only, pattern kept, strength 0: {ln(v['PATTERN'])}, {v['PATTERN'][0] / ref:.0%} of it")
    print('  mean change on the labelled ink px, in reader units (mean, mean size), by direction:', [{k: [round(x, 4) for x in q] for k, q in z.items()} for z in ADD]); json.dump(dict({k: list(map(float, q)) for k, q in v.items()}, ref=ref, word='LEARNS THE CUE' if bad else 'under half', each={k: [x.mean(1).tolist() for x in q] for k, q in V.items()}, dry=a.dry, code=A.md5f(os.path.abspath(__file__)), seal=A.md5f(a.seal), l3=A.md5f(a.l3)), open(a.result, 'w'), indent=1, default=float)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'weights', 'seal', 'l3', 'result')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); main(p.parse_args())
