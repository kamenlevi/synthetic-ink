"""lab learned4 mk.py: makes gen4b.py, ratio.py, see_fill.py from lab learned3's passed files by named replacements, so that the difference is these lines and nothing else"""
import hashlib, sys
A, B = 'LABS/learned3', 'LABS/learned4'
def make(src, md5, dst, R):
    s = open(f'{A}/code/{src}').read(); assert hashlib.md5(s.encode()).hexdigest() == md5, src
    for a, b in R: assert s.count(a) == 1, (src, s.count(a), a[:80]); s = s.replace(a, b)
    open(f'{B}/code/{dst}', 'w').write(s); print(dst, hashlib.md5(s.encode()).hexdigest())
G = [("H3 = 'LABS/learned3'", "H3 = 'LABS/learned4'"),
 ('"""lab learned3 gen4.py: L4,', '"""lab learned4 gen4b.py (lab learned3\'s gen4.py 27dbc190, changed by code/mk.py only: saves every SAVE seconds and goes on by itself, crops read into memory once, TEACH=AB1 adds side A\'s letters, mode card, the wall clock in the speed test): L4,'),
 ("usage: test | fit SIDE HALF|all SEED STEPS |", "usage: test | card | speed N | fit SIDE HALF|all SEED STEPS |"),
 # the running average in one call instead of one per tensor; same numbers
 ("[E[k].mul_(d).add_(v, alpha=1 - d) if v.is_floating_point() else E[k].copy_(v) for k, v in M.state_dict().items()]", "torch._foreach_mul_(EL, d); torch._foreach_add_(EL, ML, alpha=1 - d)"),
 ("mps = DEV == 'mps'\n", "mps = DEV == 'mps'; save = float(os.environ.get('SAVE', 0)); ts = time.time()\n"),
 ("    for t in range(t1, steps):\n", "    EL, ML = [E[k] for k in E], [v for v in M.state_dict().values()]; assert all(v.is_floating_point() for v in ML)\n    for t in range(t1, steps):\n"),
 ("m = {k: v.clone() for k, v in M.state_dict().items()}; M.load_state_dict(E)", "m = {k: v.clone() for k, v in M.state_dict().items()}; M.load_state_dict(E); M.eval()"),
 ("M.load_state_dict(m); o =", "M.load_state_dict(m); M.train(); ck and torch.save(dict(E={k: v.cpu() for k, v in E.items()}, held=r, t=t + 1), f'{ck[:-3]}_s{t + 1}.pt'); o ="),
 # one state for both ways of saving
 ("            torch.save(dict(steps=steps,", "            float(H[-1]); torch.save(dict(steps=steps,"),
 ("print(f'   saved at step {t + 1}, {time.time() - t0:.0f} s', flush=True); return None\n", "print(f'   saved at step {t + 1}, {time.time() - t0:.0f} s', flush=True); ts = time.time()\n            if piece and (time.time() - t0 > piece if piece > 0 else t + 1 - t1 >= -piece): return None\n"),
 ("        if ck and piece and t + 1 < steps and (time.time() - t0 > piece if piece > 0 else t + 1 - t1 >= -piece):", "        if ck and t + 1 < steps and ((piece and (time.time() - t0 > piece if piece > 0 else t + 1 - t1 >= -piece)) or (save and ((t + 1) % 25 == 0) and time.time() - ts > save)):"),
 ("def fit(side, half, seed, steps):\n    S, A, tr, get = data(side, half); pl = S.place[tr];", """def store(side, half):
    \"\"\"the teaching crops in memory (letter and the two far spots): half 'half' of side's places as in data(); TEACH=AB1 adds all of side A. -> places, get\"\"\"
    from base import Side; P = [(side, half)] + ([('A', 'all')] if os.environ.get('TEACH') == 'AB1' else []); Q = [data(q, h)[:3] for q, h in P]; X = np.empty((sum(len(t) for _, _, t in Q), 3, 17, 96, 96), np.uint8); D = np.empty((len(X), 96, 96), np.float32); pl, k = [], 0
    for (q, h), (S, A, tr) in zip(P, Q):
        for i in tr: X[k] = A[i][[0, 2, 3]][:, :, c, c]; D[k] = S.sd[i][c, c]; pl.append(f'{q}{S.place[i]}' if q != side else str(S.place[i])); k += 1
    return np.array(pl), X, D, lambda i, a: ((X[i, max(a - 1, 0)].astype(np.float32) - MU) / SD, D[i])
def fit(side, half, seed, steps):
    pl, X_, D_, get = store(side, half); own = np.array([not (p[0] == 'A' and os.environ.get('TEACH') == 'AB1') for p in pl]); tr = np.arange(len(pl));"""),
 ("u = np.unique(pl); hp =", "u = np.unique(pl[own]); hp ="),
 ("sys.exit(7)\n    torch.save({k: v.cpu() for k, v in M.state_dict().items()}, f'{H3}/big/G4_{side}_{half}_{seed}.pt');", "sys.exit(7)\n    choose(side, half, seed);"),
 ("def clock():", """def speed(n=60):
    \"\"\"the real network on the real crops: seconds a step after 20 steps of warming up, nothing kept\"\"\"
    pl, X_, D_, get = store('B', '0'); n = int(n); t = []; os.environ.pop('MAXMIN', None)
    for k in (20, 20 + n): a = time.time(); train(get, len(pl), k, 0); t.append(time.time() - a)
    print(f'SPEED {len(pl)} letters in memory; {(t[1] - t[0]) / n:.3f} s a step; 8000 steps = {(t[1] - t[0]) / n * 8000 / 60:.0f} minutes', flush=True)
def choose(side, half, seed):
    \"\"\"the test page amendment, point 2: the kept state with the lowest held-out loss (real letters switch ink + bare spots switch bare) becomes the painter; the last one lies beside it as _last\"\"\"
    import glob; f = f'{H3}/big/G4_{side}_{half}_{seed}'; L = sorted((torch.load(p, weights_only=False) for p in glob.glob(f + '_s*.pt')), key=lambda q: q['t']); len(L) >= 5 or sys.exit('too few states'); v = [q['held'][0] + q['held'][2] for q in L]; k = int(np.argmin(v)); [print(f"   step {q['t']}: real, switch ink {q['held'][0]:.4f}, switch bare {q['held'][1]:.4f}; bare, switch bare {q['held'][2]:.4f}, switch ink {q['held'][3]:.4f}; sum {x:.4f}{' <- used' if j == k else ''}") for j, (q, x) in enumerate(zip(L, v))]; torch.save(L[-1]['E'], f + '_last.pt'); torch.save(L[k]['E'], f + '.pt')
def card():
    \"\"\"the one short turn on the card: the self-test, then the speed\"\"\"
    a = time.time(); test(int(os.environ.get('TSTEPS', 1200))); print(f'self-test {time.time() - a:.0f} s', flush=True); speed(); print(f'card turn {time.time() - a:.0f} s', flush=True)
def clock():"""),
 ("paint=lambda: paint(*av[1:6]), time=clock)", "paint=lambda: paint(*av[1:6]), time=clock, card=card, speed=lambda: speed(*av[1:2]))"),
 ("print('PASS' if q else 'FAIL', n)", "print('PASS' if q else 'FAIL', n, flush=True)")]
make('gen4.py', '27dbc19056638ba2843b46c7e6bb5291', 'gen4b.py', G)
make('ratio.py', '46a0411140622cbc09fbf7782fa9fdc7', 'ratio4.py', [("sys.path.insert(0, 'LABS/learned3/code'); import gen4 as G,", "sys.path.insert(0, 'LABS/learned4/code'); import gen4b as G,")])
S3 = open(f'{A}/code/see_fill.py').read(); make('see_fill.py', hashlib.md5(S3.encode()).hexdigest(), 'copies4.py', [("H3 = 'LABS/learned3'", "H3 = 'LABS/learned4'"), ("sys.path.insert(0, f'{H3}/code')", "sys.path.insert(0, 'LABS/learned3/code')"), ('"""lab learned3 see_fill.py: the test page. usage: copies |', '"""lab learned4 copies4.py = lab learned3\'s see_fill.py on this lab\'s painter; ONLY the mode copies is used here (the reading is see4.py). usage: copies |')])
