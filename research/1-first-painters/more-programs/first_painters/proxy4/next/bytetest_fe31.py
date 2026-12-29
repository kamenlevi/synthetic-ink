"""(208) / the checker 03:29: FE3.1 (train3arms16 90c56607) vs FE3 (train3arms15 ebc6a6be), BYTE TEST on 40 pairs (as gate_fe3's G7): cell 0B, seed 512, duo() with rng([seed, 8686, k, 0]), k = 0..39.
Mode FE3: crops / labels byte-identical on every pair where FE3.1 drew no redraw (REDRAWS unchanged across the call); every pair with a redraw is logged (it differs by design).
Modes X / FE / FE2: byte-identical on all 40 pairs (the branch is FE3-only). No LAB file is imported or run."""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms15 as Q, train3arms16 as Q16
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'out')]; a = p.parse_args(); s = int(a.seed)
Q.A.md5f(Q.__file__) == 'ebc6a6be7d5ffe8c0af8f39e4d5925c3' or sys.exit('not train3arms15 ebc6a6be'); Q16.A.md5f(Q16.__file__) == '90c56607bb5a7672e7838747e9ad5953' or sys.exit('not train3arms16 90c56607')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
def pool(mod, mode): mod.MODE = mode; mod.LOG = None; return mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
eq = lambda u, v: all(np.array_equal(x, y) for x, y in zip(u, v)); R = dict(fe3_same=0, fe3_redrawn=0, fe3_diff_without_redraw=0, redraw_pairs=[], other_modes={})
P15, P16 = pool(Q, 'FE3'), pool(Q16, 'FE3')
for k in range(40):
    u = P15.duo(np.random.default_rng([seed, 8686, k, 0]))[:4]; r0 = Q16.REDRAWS[0]; v = P16.duo(np.random.default_rng([seed, 8686, k, 0]))[:4]; nr = Q16.REDRAWS[0] - r0
    if nr: R['fe3_redrawn'] += 1; R['redraw_pairs'].append(dict(k=k, redraws=nr, same=eq(u, v)))
    elif eq(u, v): R['fe3_same'] += 1
    else: R['fe3_diff_without_redraw'] += 1
for md in ('X', 'FE', 'FE2'):
    PA, PB = pool(Q, md), pool(Q16, md); R['other_modes'][md] = all(eq(PA.duo(np.random.default_rng([seed, 8686, k, 0]))[:4], PB.duo(np.random.default_rng([seed, 8686, k, 0]))[:4]) for k in range(40))
R['PASS'] = R['fe3_diff_without_redraw'] == 0 and all(R['other_modes'].values()); R['code'] = dict(t15=Q.A.md5f(Q.__file__), t16=Q16.A.md5f(Q16.__file__), me=Q.A.md5f(os.path.abspath(__file__)))
print(json.dumps(R, indent=1)); json.dump(R, open(a.out, 'w'), indent=1)
