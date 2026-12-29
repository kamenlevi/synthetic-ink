"""lab learned4 mk4c.py: makes gen4c.py, ratio4c.py, paint4c.py, copies4c.py from the passed or filed files by named replacements; the difference is these lines and nothing else. gen4c = gen4b plus (1) the outline's map carries the switch's sign, (2) the painter starts from the exactly solved linear painter (lin.py) and learns what it misses"""
import hashlib, os; D = 'LABS/learned4/code'
def make(a, md, b, R):
    s = open(f'{D}/{a}').read(); assert hashlib.md5(s.encode()).hexdigest() == md, a
    for x, y, *n in R: assert s.count(x) == (n[0] if n else 1), (b, s.count(x), x[:60]); s = s.replace(x, y)
    open(f'{D}/{b}', 'w').write(s); print(b, hashlib.md5(s.encode()).hexdigest())
NET = '''class Net(nn.Module):
    """Core plus the linear start. xin as before; the linear part wants its (5 x 5) surroundings noisy too, so px outside the region get a fixed noise Z of the right strength for it alone. W, b, Z, on are kept with the weights, so a painter's file holds all it needs; on = 0: no linear part"""
    def __init__(s, w=W0, L=17, t=128):
        super().__init__(); s.core = Core(w, L, t); s.register_buffer('Z', torch.randn((1, L, 96, 96), generator=torch.Generator().manual_seed(972213))); s.register_buffer('W', torch.zeros(2, 29, L, L, 5, 5)); s.register_buffer('b', torch.zeros(2, 29, L)); s.register_buffer('on', torch.zeros(1))
    def set(s, T): s.W.copy_(T['W']); s.b.copy_(T['b']); s.on.fill_(1.)
    def forward(s, x, R, K, ink, lam):
        a, q = (v[:, None, None, None] for v in al(lam)); xt = torch.where(R[:, None] > 0, x, a * x + q * s.Z[..., :x.shape[-2], :x.shape[-1]]); return s.core(x, R, K * (2 * ink[:, None, None] - 1), ink, lam) + s.on * LI.v(dict(W=s.W, b=s.b), xt, K, ink, lam)
al = lambda lam:'''
make('gen4b.py', '54bf931f54bd74bc2ba6b69a3f6a30fc', 'gen4c.py', [
 ('"""lab learned4 gen4b.py (', '"""lab learned4 gen4c.py = gen4b.py 54bf931f changed by code/mk4c.py only: the outline carries the switch\'s sign, and the painter starts from the exactly solved linear painter (lin.py). gen4b.py was ('),
 ('import numpy as np, torch, torch.nn as nn, torch.nn.functional as F;', 'import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, lin as LI;'),
 ('class Net(nn.Module):', 'class Core(nn.Module):'), ('al = lambda lam:', NET),
 ('ck=None, piece=0):', 'ck=None, piece=0, tab=None):'), ('M = Net(width, L=L).to(DEV);', 'M = Net(width, L=L); tab and M.set(tab); M = M.to(DEV);'),
 ("hold = np.flatnonzero([p in hp for p in pl]); M = train(", "hold = np.flatnonzero([p in hp for p in pl]); T = np.setdiff1d(tr, hold); tab = LI.tables([get(i, 0) for i in T], [get(i, 2 + int(i) % 2) for i in T], 2, 4); print(len(T), 'letters in the linear start', flush=True); M = train("),
 ("piece=float(os.environ.get('PIECE', 0)))\n    if M is None", "piece=float(os.environ.get('PIECE', 0)), tab=tab)\n    if M is None"),
 ('/big/G4_{side}', '/big/G4C_{side}', 3), ('/big/G4P_{side}', '/big/G4PC_{side}'), ('/big/G4_test.ck', '/big/G4C_test.ck')])
if __name__ == '__main__':
    m = lambda f: hashlib.md5(open(f'{D}/{f}', 'rb').read()).hexdigest()
    make('ratio4.py', m('ratio4.py'), 'ratio4c.py', [('import gen4b as G', 'import gen4c as G'), ('/big/G4_{side}', '/big/G4C_{side}'), ('/big/RATIO_{side}_{half}_{seed}.npz', '/big/RATIOC_{side}_{half}_{seed}{tag}.npz'),
        ('def main(side, half, seed, n=9999):', 'def alone(M):\n    """the linear painter by itself: gen4c.Net.forward without the learned network (the checker 08:31:04, C; the test page point 11)"""\n    def f(x, R, K, ink, lam): a, q = (v[:, None, None, None] for v in G.al(lam)); return G.LI.v(dict(W=M.W, b=M.b), torch.where(R[:, None] > 0, x, a * x + q * M.Z), K, ink, lam)\n    return f\ndef main(side, half, seed, part=0, of=1):\n    """part p of q = every q-th letter; each letter has its own noise number, so parts side by side give the same numbers as one run"""'),
        ("np.flatnonzero(S.fit if half == '0' else ~S.fit)[:int(n)]", "np.flatnonzero(S.fit if half == '0' else ~S.fit)[int(part)::int(of)]; tag = '' if int(of) == 1 else f'_part{part}'; T = []"),
        ("o.append(losses(M, x, f([r] * 3), f([k] * 3), 920950 + int(i)))", "o.append(losses(M, x, f([r] * 3), f([k] * 3), 920950 + int(i))); T.append(losses(alone(M), x, f([r] * 3), f([k] * 3), 920950 + int(i)))"),
        ("L=L, idx=te, place=S.place[te]); print(f'side {side}, {len(te)} letters never taught, {len(set(S.place[te]))} places'); show(L, S.place[te])", "L=L, T=np.array(T), idx=te, place=S.place[te]); of == 1 and tell(L, np.array(T), S.place[te], side)\ndef tell(L, T, pl, side): print(f'side {side}, {len(pl)} letters never taught, {len(set(pl))} places\\nTHE TRAINED PAINTER (the gate)'); show(L, pl); print('THE LINEAR TABLES ALONE, same letters, same noise (no gate)'); show(T, pl); g = lambda q: ((q[:, 0, 0] - q[:, 0, 1]).mean() / q[:, 0, 0].mean() * 100, (q[:, 1, 1] - q[:, 1, 0]).mean() / q[:, 1, 1].mean() * 100); print('gain of the switch, %% of the loss, on letters / on bare spots: trained %+.2f / %+.2f, tables alone %+.2f / %+.2f' % (*g(L), *g(T)))\ndef join(side, half, seed, of): Z = [np.load(f'{G.H3}/big/RATIOC_{side}_{half}_{seed}_part{p}.npz') for p in range(int(of))]; q = {k: np.concatenate([z[k] for z in Z]) for k in ('L', 'T', 'idx', 'place')}; j = np.argsort(q['idx']); q = {k: v[j] for k, v in q.items()}; assert len(set(q['idx'])) == len(j); np.savez(f'{G.H3}/big/RATIOC_{side}_{half}_{seed}.npz', **q); tell(q['L'], q['T'], q['place'], side)"),
        ("else main(*av[:4])", "else join(*av[1:5]) if av[0] == 'join' else main(*av[:3], *map(int, av[3:5]))"),
        ("usage: ratio.py SIDE HALF SEED [N] | test", "usage: ratio4c.py SIDE HALF SEED [PART OF] | join SIDE HALF SEED OF | test")])
    make('paint4.py', m('paint4.py'), 'paint4c.py', [('import gen4b as G', 'import gen4c as G'), ('/big/G4_B_0_0.pt', '/big/G4C_B_0_0.pt'), ('/big/G4P_B_0_0.npz', '/big/G4PC_B_0_0.npz', 2), ('/big/G4P_part{', '/big/G4PC_part{', 2),
        ('def paint(kind, n, part=0, of=1):', 'def alone(M):\n    """the linear painter by itself: gen4c.Net.forward without the learned network"""\n    def f(x, R, K, ink, lam): a, q = (v[:, None, None, None] for v in G.al(lam)); return G.LI.v(dict(W=M.W, b=M.b), torch.where(R[:, None] > 0, x, a * x + q * M.Z), K, ink, lam)\n    return f\ndef paint(kind, n, part=0, of=1):'),
        ('M = net(); O = {1.: [], 0.: []}; t = time.time()', 'M = net(); O = {(q, w): [] for q in (0, 1) for w in (1., 0.)}; t = time.time(); N = (M, alone(M))'),
        ('for w in O: O[w].append(np.clip(np.rint(fill(M,', 'for q, w in O: O[q, w].append(np.clip(np.rint(fill(N[q],'),
        ('ink=np.concatenate(O[1.]), bare=np.concatenate(O[0.])', 'ink=np.concatenate(O[0, 1.]), bare=np.concatenate(O[0, 0.]), lin=np.concatenate(O[1, 1.]), lin_t=np.concatenate(O[1, 0.])')])
    make('copies4.py', m('copies4.py'), 'copies4c.py', [('/big/G4P_B_0_0.n', '/big/G4PC_B_0_0.n')])
    make('see4.py', '1f029f245a224813c01e5ce4a1226e4b', 'see4c.py', [('"""lab learned4 see4.py: the one reading of painter L4 (', '"""lab learned4 see4c.py = see4.py 1f029f24 changed by code/mk4c.py only: the painter is gen4c.py, and two arms more, lin and lin_t = the linear painter alone, ink and bare from the same noise (what does learning add?). The one reading of painter L4 ('),
        ("'twin', 'diff']; NEW = {'ink', 'twin'}", "'twin', 'diff', 'lin', 'lin_t']; NEW = {'ink', 'twin', 'lin', 'lin_t'}"), ("'G4P_B_0_0'", "'G4PC_B_0_0'"), ("twin = put('ink'), put('bare')", "twin = put('ink'), put('bare'); la, lt = put('lin'), put('lin_t')"), ('-> (11, 17, 128, 128)', '-> (13, 17, 128, 128)'),
        ('twin=twin, diff=N + ink - twin); host', 'twin=twin, diff=N + ink - twin, lin=la, lin_t=lt); host'), ("LOCK_SEE4.txt", "LOCK_SEE4C.txt"), ("{L4}/code/see4.py", "{L4}/code/see4c.py"),
        ("(('L4 ink minus its twin', 'ink', 'twin'),", "(('L4 ink minus its twin', 'ink', 'twin'), ('the linear painter alone, minus its twin', 'lin', 'lin_t'), ('learning added: ink minus the linear one', 'ink', 'lin'), ('linear twin minus near', 'lin_t', 'near'),"),
        ('bare=X[2][None][:, :, c, c]), {i: 0}); V, k', 'bare=X[2][None][:, :, c, c], lin=X[0][None][:, :, c, c], lin_t=X[2][None][:, :, c, c]), {i: 0}); V, k'), ('bare=S.x(i)[2][None][:, :, c, c]), {i: 0}', 'bare=S.x(i)[2][None][:, :, c, c], lin=S.x(i)[0][None][:, :, c, c], lin_t=S.x(i)[2][None][:, :, c, c]), {i: 0}')])
