"""look_sense.py (lab scale128, BIG2): which changes of a crop's look move our small readers, and by how much? No letter, no label, no score. The same crops of TRAINING papyrus without a blanked px (half from Paris 4's half P4A, half from today's 0139 training windows) are read as they are and with ONE change (looks.py), by RALLP_S 511 to 513. A reader that has learned to look past a change answers the same.
  run N OUT       N crops, half and half; prints a table, OUT = json
Printed for the middle 64 x 64 px: how far the chance of ink moves on average; how far the crop's level moves (logits; spread over crops); how well the order of the px inside the crop is kept (rank correlation). Beside it the same three numbers between two starts on untouched crops: what training luck alone does."""
import sys, os; os.environ['DEV'] = 'cpu'; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, torch, holes as H, looks as K, big1 as B
from scipy.stats import spearmanr
W = 'LABS/first_painters/data/pod_out/c1222-real1s/out/out/T3__RALLP_S__0B__s%d.pt'
def crops(N, seed=893997):
    r = np.random.default_rng(seed); R2, px, a2, _ = B.Q.frozen(); DP = R2.A.Data(f'{B.Q.P4D}/kits/kit_P4B', 0); sp = json.load(open(f'{B.Q.F}/data/proxy4/grounds/full255/SPLIT3.json'))['cells']['0B']; D = R2.A.Data(f'{B.Q.F}/data/cgen5/pack', 0); tr = [n for n in D.names if n in set(sp['train']) and D.q[n]['sample'] == 'PHerc0139']; not set(tr) & set(sp['test']) or sys.exit('split'); o = []
    for src, names, Q in ((DP, DP.names, 'P4'), (D, tr, '0139')):
        c = 0
        while c < N // 2:
            w = names[int(r.integers(len(names)))]; y, x = (int(q) for q in r.integers(72, 825, 2)); v = np.array(src.V(w)[:, y:y + 128, x:x + 128]); pap = np.asarray(src.P(w), bool)
            if (v == 0).all(0).any() or not pap[y:y + 128, x:x + 128].all(): continue
            q = np.asarray(src.V(w)[:, ::8, ::8])[:, pap[::8, ::8]]; lo, m, hi = np.percentile(q, [25, 50, 75]); o.append((Q, torch.from_numpy((v.astype(np.float32) - np.float32(m)) / np.float32(max(hi - lo, 1)))[None])); c += 1
    return o
def changes():
    """name -> function(crop number, crop) -> changed crop; one change at a time, at a set strength; odd and even crops get the two ends of a range"""
    A = np.random.default_rng(893996).standard_normal((4096, 7)).astype(np.float32) * .1; Q = K.key(A); no = torch.zeros(1, 128, 128, dtype=torch.bool); go = lambda j, x, *v: K.look(x, no, K.row(*v), Q[j:j + 1], torch); z = torch.linspace(-1, 1, 17)[None, :, None, None]; F = {}; dr = lambda j, n: K.draw(Q[j:j + 1])[0, K.AT[n]]
    F['whole crop x 1.28'] = lambda j, x: x * 1.28; F['whole crop + .3'] = lambda j, x: x + .3; F['tilt .1 (what they were taught)'] = lambda j, x: x + (.1 if j % 2 else -.1) * z
    F['shift by 1 layer'] = lambda j, x: go(j, x, None, 1 if j % 2 else -1); F['shift by 2 layers'] = lambda j, x: go(j, x, None, 2 if j % 2 else -2)
    F['sheet .65 x as thick (0211)'] = lambda j, x: go(j, x, 'stretch', 0, .65); F['sheet 1.25 x as thick (0814)'] = lambda j, x: go(j, x, 'stretch', 0, 1.25); F['contrast x 2 (towards 0211)'] = lambda j, x: go(j, x, 'profile', 0, 2.); F['contrast x .5 (towards 0814)'] = lambda j, x: go(j, x, 'profile', 0, .5)
    F['layer curve, at random'] = lambda j, x: go(j, x, 'curve', 0, *dr(j, 'curve')); F['gamma .7 / 1.5'] = lambda j, x: go(j, x, 'gamma', 0, .7 if j % 2 else 1.5, 0); F['slope, sd .3'] = lambda j, x: go(j, x, 'shade', 0, .3 * K.SD, *dr(j, 'shade')[1:]); F['layers mixed .4'] = lambda j, x: go(j, x, 'mix', 0, .4)
    for q in (.5, .7, 1., 1.5): F[f'blur {q} px'] = lambda j, x, q=q: go(j, x, 'sharp', 0, 1, q, 0)
    F['sharpened 1.5'] = lambda j, x: go(j, x, 'sharp', 0, 0, 1, 1.5)
    for q in (.1, .2): F[f'noise sd {q}'] = lambda j, x, q=q: go(j, x, 'noise', 0, q * K.SD, .5)
    F['all at random (looks.py)'] = lambda j, x: K.look(x, no, K.draw(Q[j:j + 1]), Q[j:j + 1], torch); return F
@torch.no_grad()
def run(N, out):
    N = int(N); C = crops(N); F = changes(); t = time.time(); mid = lambda a: a[0, 32:96, 32:96].numpy().astype(np.float64); sg = lambda a: 1 / (1 + np.exp(-a)); T = {}; base = {}; H.M.exact(torch)
    for s in (511, 512, 513):
        n = H.load(W % s, 'S'); f = lambda x: mid(n.body(n.stem(x[:, None]))); base[s] = [f(x) for _, x in C]
        for k, g in F.items():
            for j, (q, x) in enumerate(C): a, b = base[s][j], f(g(j, x)); T.setdefault((k, q), []).append((np.abs(sg(b) - sg(a)).mean(), (b - a).mean(), spearmanr(a.ravel(), b.ravel())[0]))
        print(f'start {s}: {time.time() - t:.0f} s', flush=True)
    for a, b in ((511, 512), (511, 513), (512, 513)):
        for j, (q, _) in enumerate(C): u, v = base[a][j], base[b][j]; T.setdefault(('another start, same crop', q), []).append((np.abs(sg(u) - sg(v)).mean(), (v - u).mean(), spearmanr(u.ravel(), v.ravel())[0]))
    print(f'{N} crops, 3 starts. chance moves | level: mean, spread | order kept      Paris 4 || 0139')
    for k in list(F) + ['another start, same crop']: print(f'{k:34s}', ' || '.join(f'{r[:, 0].mean():.3f} | {r[:, 1].mean():+.2f}, {r[:, 1].std(ddof=1):.2f} | {r[:, 2].mean():.2f}' for r in (np.array(T[k, q]) for q in ('P4', '0139'))), flush=True)
    json.dump({f'{k}|{q}': np.array(v).tolist() for (k, q), v in T.items()}, open(out, 'w')); print(f'peak {B.R.foot():.0f} MB')
if __name__ == '__main__': run(*sys.argv[2:]) if sys.argv[1] == 'run' else print(__doc__)
