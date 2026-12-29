""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import ast, hashlib, types
NX = 'LABS/first_painters/code/proxy4/next/train3arms15.py'; DV = 'LABS/loop_r5/dv.py'; assert hashlib.md5(open(DV, 'rb').read()).hexdigest() == '29f5092ea93227944d61e8c25cb77fc1'
sys.path.insert(0, os.path.dirname(NX)); sys.path.insert(0, os.path.dirname(DV)); want = {'w_fe', 'A_FE3', 'OFF_FE3', 'M_FE2', 'XS_FE', 'YS_FE', 'KREF_H', 'F_FE3'}; ns = {'np': np, 'cv2': cv2, 'math': __import__('math')}          # only the constants and the edge curve are taken from the trainer's file, nothing else in it runs
for n in ast.parse(open(NX).read()).body:
    names = {n.name} if isinstance(n, ast.FunctionDef) else {e.id for t in n.targets for e in ast.walk(t) if isinstance(e, ast.Name)} if isinstance(n, ast.Assign) else set()
    if names & want: exec(compile(ast.Module([n], []), NX, 'exec'), ns)
X15 = types.SimpleNamespace(**{k: ns[k] for k in want if k in ns}); print('constants', {k: v for k, v in vars(X15).items() if k != 'w_fe'})
import dv
def near(v, ins):
    m = np.stack(ins).astype(np.float32); V = np.stack(v) * m; N = m @ m.T; a = V @ m.T; b = (V * V) @ m.T; c = V @ V.T; r = (c / N - a * a.T / N ** 2) / np.sqrt(np.maximum((b / N - (a / N) ** 2) * (b.T / N - (a.T / N) ** 2), 1e-9)); r[N < 300] = 0; np.fill_diagonal(r, 0); return 'near copies %.3f, median nearest r %.2f, largest %.2f' % ((r.max(1) >= .5).mean(), np.median(r.max(1)), r.max())
q = (slice(8, 13), slice(32, 96, 2), slice(32, 96, 2)); base_p = dict(A=tuple(X15.A_FE3), j=0, g=1.0, m=float(X15.M_FE2), z=0.0, gaps=[])
for s in 'AB':
    S = Side(s); p = np.load(f'{HERE}/out/P11_{s}_0.npz'); idx, X = p['idx'], p['X']; J = np.random.default_rng(900090).permutation(len(idx))[:120]; ins, V = [], {k: [] for k in ('version 9 (r5ink)', 'real letters', 'parent, strengths spread .75 +- .60', 'parent, every strength .75', 'parent, every strength 1.5')}
    for j in J:
        i = idx[j]; A = S.x(i); B = A[1]; sd = S.sd[i]; K = sd <= 0; ins.append(np.repeat(K[None, 32:96:2, 32:96:2], 5, 0).ravel()); g = np.random.default_rng([900095, int(i)]); k = -9.
        while k < .1: k = .75 + .6 * g.standard_normal()
        D = [X[j].astype(np.float32) - B, A[0].astype(np.float32) - B]
        for kk in (k, .75, 1.5): D.append(np.clip(np.rint(B + dv.fe3_dv(B, kk, X15.w_fe(K) > 0, int(S.s[i]), K, base_p, X15)), 0, 255) - B)
        for v, d in zip(V.values(), D): v.append(d[q].ravel().astype(np.float32))
    for n, v in V.items(): print(s, f'{n:38s}', near(v, ins))
