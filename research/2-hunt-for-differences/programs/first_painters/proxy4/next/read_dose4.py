"""The ONE reading of PLAN_DIAG_0814 D2 (the test rules): two scrolls x two strengths, gate4's own gain and rule. Diagnosis on painted crops, never a result; no painter passes or fails by it.
Gain = AUC inside a crop with paint minus AUC of the same crop without it. HELD-OUT = painted letters of the same scroll and strength from the OTHER HALF of the same fold (0A for 0B, 1A for 1B; no window and no place in common, asserted; 320 crops). Fold 0 holds only 10 places of 0814, too few to judge by. Real ink in those windows is ignored by the labels, never scored; OWN = the letters it trained on (320). LEARNED if the lower 95 % end is above +.05; TOO HARD TO LEARN if the mean is under +.05 or the range takes in 0; else OPEN (gate4.py's rule and gate4.add's ranges: places and seeds).
CONTROLS, must repeat the gate: 0139 at .170 LEARNED and 0814 at .068 not learned; else D2 IS UNINFORMATIVE and nothing below is read.
READINGS (filed before any run), 0814 at .170 / 0139 at .068:
  learned / not       STRENGTH EXPLAINS THE GATE: both scrolls' paint is learned when strong and not when weak.
  not / not           STRENGTH IS NEEDED BUT NOT ENOUGH: 0814 has something of its own (papyrus, outlines or letter count).
  learned / learned   0814 IS HARDER AT EQUAL STRENGTH, and strength makes up for it.
  not / learned       SOMETHING OF 0814's OWN DECIDES (papyrus, outlines or letter count), not strength.
  any OPEN            that cell stays open; no second stage is filed.
REPORT-ONLY: readers trained on one strength, read on the other.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import argparse, numpy as np, dose4 as T, cutter as C, stem3, cv2; G, A = T.G, T.A; OTHER = {'0B': ('0A',), '1B': ('1A',)}
def word(v, e): return 'LEARNED' if v - e > .05 else 'TOO HARD TO LEARN' if v < .05 or v - e <= 0 else 'OPEN'
def sets(a, n):
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); sp = json.load(open(a.split)); X = {}
    for c in T.SCROLL:
        for kind, cells in (('own', (c,)), ('held', OTHER[c])):
            for d in cells:
                D, TU, W, src, ink = T.world(a.pack, px, a2, d, a.split, a.ink, sp, 1, scroll=T.SCROLL[c])
                for arm in T.DOSE: p = G.pool(arm, a2, px, D, TU, W, 1, ink, src); X.setdefault((c, kind, arm), []).extend((*p.one(np.random.default_rng([7272, A.CELLS.index(d), j])), D.seg) for j in range(n // len(cells)))
        assert not {q[4][q[3][0]] for q in X[c, 'own', 'L']} & {q[4][q[3][0]] for q in X[c, 'held', 'L']}, 'REFUSED: a place on both sides'
    return X
def main(a):
    import torch; torch.set_num_threads(4); cv2.setNumThreads(1); ns = int(a.x[1]); out = a.x[0]; assert not os.path.exists(out), 'REFUSED: a reading exists'; assert a.device != 'mps' or a.go and os.path.exists(a.go), 'REFUSED: no gpuq grant'; names = {(c, arm, s): f'G4__{arm}__{c}__s{s}' for c in T.SCROLL for arm in T.DOSE for s in T.SEEDS[c][:ns]}; J = {k: json.load(open(f'{a.runs}/{v}.json')) for k, v in names.items()}
    for k, j in J.items(): assert (j['cell'], j['arm'], j['seed']) == k and A.md5f(f'{a.runs}/{names[k]}.pt') == j['weights'] and (a.dry or j['steps'] == G.STEPS and not j['dry']) and j['code'] == G.code(), f'REFUSED: {k}'
    cg5, px, a2, run = A.frozen(); X = sets(a, a.n); U = {}; f = lambda m, L, k: np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in L[b:b + 16]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 16)])
    for (c, arm, s), v in names.items():
        m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(f'{a.runs}/{v}.pt', map_location='cpu')); m = m.to(a.device).eval()
        with torch.no_grad():
            for kind, d in (('own', arm), ('held', arm), ('held', 'LH'[arm == 'L'])): L = X[c, kind, d]; U[c, arm, s, kind, d] = np.array([G.auc(x, q[1]) - G.auc(y, q[1]) for x, y, q in zip(f(m, L, 0), f(m, L, 2), L)])
    R = {}; show = lambda z: f'{z[0]:+.3f} [{z[0] - z[1]:+.3f}, {z[0] + z[1]:+.3f}]'; print(f"{'DRY. ' if a.dry else ''}D2, two scrolls x two strengths, {ns} seeds a condition. Diagnosis on painted crops, not a result; 95 %, places and seeds.")
    for c in T.SCROLL:
        for arm in T.DOSE:
            g = lambda kind, d: G.add([np.stack([U[c, arm, s, kind, d] for s in T.SEEDS[c][:ns]])], [np.array([q[4][q[3][0]] for q in X[c, kind, d]])]); h, o, y = g('held', arm), g('own', arm), g('held', 'LH'[arm == 'L']); w = word(*h); R[c, arm] = w; print(f"  {T.SCROLL[c]} at {T.DOSE[arm]:.3f}: held-out {show(h)} {w} | own {show(o)} | each seed {np.round([U[c, arm, s, 'held', arm].mean() for s in T.SEEDS[c][:ns]], 3).tolist()} | report-only, read on paint at {T.DOSE['LH'[arm == 'L']]:.3f}: {show(y)} | training loss {np.mean([J[c, arm, s]['train_loss'] for s in T.SEEDS[c][:ns]]):.3f}")
    print(verdict(R)); json.dump({f'{c} {arm}': w for (c, arm), w in R.items()} | dict(code=G.code(), reader=A.md5f(os.path.abspath(__file__))), open(out, 'w'), indent=1)
def verdict(R):
    if R['0B', 'H'] != 'LEARNED' or R['1B', 'L'] == 'LEARNED': return 'CONTROLS FAILED: D2 IS UNINFORMATIVE'
    q = R['1B', 'H'], R['0B', 'L']
    if 'OPEN' in q: return f'CONTROLS HOLD. 0814 at .170: {q[0]}; 0139 at .068: {q[1]}. An OPEN cell stays open'
    return 'CONTROLS HOLD. ' + {(1, 0): 'STRENGTH EXPLAINS THE GATE', (0, 0): "STRENGTH IS NEEDED BUT NOT ENOUGH: 0814 has something of its own (papyrus, outlines or letter count)", (1, 1): '0814 IS HARDER AT EQUAL STRENGTH, and strength makes up for it', (0, 1): "SOMETHING OF 0814's OWN DECIDES (papyrus, outlines or letter count), not strength"}[tuple(int(x == 'LEARNED') for x in q)]
def power(a):
    """made-up gains on the real crops' places. Spread of a crop .12 inside a place, places .05, seeds .03 (pessimistic against the gate, whose seeds agree closely)"""
    ns = int(a.x[0]); X = sets(a, 320); r = np.random.default_rng(72)
    for c in T.SCROLL:
        g = np.array([q[4][q[3][0]] for q in X[c, 'held', 'L']]); u, i = np.unique(g, return_inverse=True); print(f'{T.SCROLL[c]}: held-out crops {len(g)} on {len(u)} places, most on one {np.bincount(i).max()} | own places', len({q[4][q[3][0]] for q in X[c, 'own', 'L']}))
        for e in (0., .01, .03, .05, .08, .10, .14): w = [word(*G.add([e + r.normal(0, .05, len(u))[i] + r.normal(0, .12, len(i)) + r.normal(0, .03, (ns, 1)) + r.normal(0, .05, (ns, len(i)))], [g])) for _ in range(300)]; print(f'   true gain {e:+.2f}: ' + ', '.join(f'{k} {w.count(k) / 3:.0f} %' for k in ('LEARNED', 'OPEN', 'TOO HARD TO LEARN')), flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['read', 'power']); [p.add_argument(x) for x in ('pack', 'split', 'ink')]; p.add_argument('x', nargs='+'); p.add_argument('--device', default='cpu'); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    if a.cmd == 'read': a.runs = a.x.pop(0); main(a)
    else: power(a)
