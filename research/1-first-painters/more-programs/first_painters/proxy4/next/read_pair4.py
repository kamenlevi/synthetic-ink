"""PAIRED BLANKS, the ONE reading (filed before any run). Training-recipe test on painted crops, tuning ground, never a result.
CONDITIONS, 4 seeds each, 19,200 steps, all on this Mac's GPU, usual blanks (L, H) against paired blanks (PL, PH): 0814 at .068 = THE QUESTION; 0139 at .068 = the same question on the other scroll, second; 0814 at .170 = does pairing harm or help stronger paint, third. Only the first decides; the other two are printed beside it.
GAIN = AUC inside a painted crop minus AUC of the same crop without paint. HELD-OUT = painted letters of the same scroll and strength in the other half of the same fold (0A / 1A), no window or place in common. Same crops, letters and seeds for both recipes. Ranges: gate4.add, 95 %, places and seeds.
READING:
 1 MEMORY: AUC of the answers to the UNPAINTED own spots against their labels (.50 = remembers nothing). Usual should be clearly above .50 (the checker found +.236 on 0814 in the gate's readers); paired must come within .05 of .50 (the mean), else the pairing did not do its job and 2 is only printed.
 2 HELD-OUT PAINT, paired minus usual: HELPS if the lower end is above 0; HARMS if the upper end is under 0; else NOT SHOWN.
 3 Does the paired reader pass the gate's own bar (LEARNED: lower end above +.05; TOO HARD: mean under +.05 or range takes in 0; else OPEN)? 'HELPS' without LEARNED means better, not good enough.
 What the pairs mean for 0814 at .068: HELPS and LEARNED = memory was in the way, and paint as weak as 0814's can be learned. HELPS only = memory was part of the reason. NOT SHOWN with memory gone = memory was not shown to be the reason; with a mean near 0, paint this faint gives this 2D reader too little. HARMS = pairing is dropped.
 4 TOO HARD means 'clearly under what 0139 gave', not 'nothing': power as in POWER_D2.txt (a true +.10 is called LEARNED in 46 %).
Real ink can't be paired: any later comparison of paint with real ink must say that the recipes differ.
One try: no second version of the pairing is read on these crops. Whatever comes out, the gate's verdict stands; a recipe goes on only through a new gate run with fresh seeds.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, pair4 as P; G, A, T = P.G, P.A, P.T
COND = (('1B', 'L', 'PL'), ('0B', 'L', 'PL'), ('1B', 'H', 'PH')); OTHER = {'0B': '0A', '1B': '1A'}
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'runs', 'result')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); a = p.parse_args(); assert not os.path.exists(a.result), 'REFUSED: read once already'; assert a.device != 'mps' or a.go and os.path.exists(a.go), 'REFUSED: no gpuq grant'; import torch; torch.set_num_threads(4); cv2.setNumThreads(1); cg5, px, a2, run = A.frozen(); sp = json.load(open(a.split)); O = {}; ns = 2 if a.dry else 4
    show = lambda v: f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'; word = lambda v: 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'; ch = lambda v: 'HELPS' if v[0] - v[1] > 0 else 'HARMS' if v[0] + v[1] < 0 else 'NOT SHOWN'
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}PAIRED BLANKS, {ns} seeds a condition, painted crops, tuning ground, not a result; 95 %, places and seeds.")
    for c, u, w in COND:
        X = {}
        for kind, d in (('own', c), ('held', OTHER[c])): D, TU, W, src, ink = T.world(a.pack, px, a2, d, a.split, a.ink, sp, 1, scroll=T.SCROLL[c]); q = G.pool(u, a2, px, D, TU, W, 1, ink, src); X[kind] = [(*q.one(np.random.default_rng([7474, A.CELLS.index(d), j])), D.seg) for j in range(a.n)]
        pl = {k: np.array([q[4][q[3][0]] for q in v]) for k, v in X.items()}; assert not set(pl['own']) & set(pl['held']), 'REFUSED: a place on both sides'; U = {}
        for arm in (u, w):
            for s in T.SEEDS[c][:ns]:
                f = f'{a.runs}/G4__{arm}__{c}__s{s}'; J = json.load(open(f + '.json')); assert (J['arm'], J['cell'], J['seed'], J['device']) == (arm, c, s, 'mps') and A.md5f(f + '.pt') == J['weights'] and J['code'] == G.code() and (a.dry or J['steps'] == G.STEPS and not J['dry']), f'REFUSED: {f}'; m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(f + '.pt', map_location='cpu')); m = m.to(a.device).eval()
                go = lambda L, k: np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k]) for q in L[b:b + 16]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 16)])
                with torch.no_grad():
                    for k, L in X.items(): i, o = (np.array([G.auc(x, q[1]) for x, q in zip(go(L, g), L)]) for g in (0, 2)); U[arm, s, k] = i - o; U[arm, s, k, 'memory'] = o - .5
        st = lambda arm, *k: np.stack([U[(arm, s, *k)] for s in T.SEEDS[c][:ns]]); print(f"{T.SCROLL[c]} at {T.DOSE[u]:.3f}, {a.n} crops each, {len(set(pl['own']))} own and {len(set(pl['held']))} held-out places")
        for nm, arm in (('usual blanks ', u), ('paired blanks', w)): h, o, me, mh = G.add([st(arm, 'held')], [pl['held']]), G.add([st(arm, 'own')], [pl['own']]), G.add([st(arm, 'own', 'memory')], [pl['own']]), G.add([st(arm, 'held', 'memory')], [pl['held']]); O[f'{c} {arm}'] = dict(held=h, own=o, memory=me, word=word(h)); print(f'  {nm}: held-out gain {show(h)} {word(h)} | own gain {show(o)} | MEMORY of unpainted own spots .50 {show(me)} (held-out spots .50 {show(mh)}) | each seed {st(arm, "held").mean(1).round(3).tolist()}')
        d = G.add([st(w, 'held') - st(u, 'held')], [pl['held']]); O[f'{c} {u} change'] = [*d, ch(d)]; print(f'  paired minus usual, held-out: {show(d)} {ch(d)}')
    m = O['1B L']['memory'], O['1B PL']['memory']; print('THE QUESTION, 0814 at .068: memory', show(m[0]), '->', show(m[1]) + ('' if abs(m[1][0]) <= .05 else ' PAIRING DID NOT DO ITS JOB, the change is only printed'), '| held-out change', O['1B L change'][2], '| paired reader', O['1B PL']['word']); json.dump(dict(O, code=G.code(), reader=A.md5f(os.path.abspath(__file__))), open(a.result, 'w'), indent=1, default=float)
if __name__ == '__main__': main()
