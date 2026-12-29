"""
Amendment 3: the 2 px split is not a clean filter, so a gain g on the fine part is measured as 1 + .76 (g - 1) (first run: 1.2 planted, 1.152 measured, G_B_real_0). train.solve's fine gain is therefore divided out by BACK = .76; checked here on other generators and another gain."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train as T; from train import *
side, f = sys.argv[1:3]; N = 240; GF = float(sys.argv[3]); BACK = .76; X, M = load(side); G = torch.load(f, weights_only=False); net = Painter(); net.load_state_dict(G['net']); ids = np.random.default_rng(850900).choice(G['train'], N, replace=False)
dep = torch.zeros(NL); dep[8:12] = torch.tensor([.03, .06, .06, .03]); get0 = T.get
def planted(X, M, i, site):
    s = list(site); p = s[0] == 9; x, x8, h, sd, ok, st = get0(X, M, i, [2] * len(s) if p else s); return (x + taper(sd)[:, None] * (dep[None, :, None, None] + (GF - 1) * (x - blur(x))) if p else x), x8, h, sd, ok, st
T.get = planted; r = []
for name, a in (('planted', 9), ('nothing planted', 2)):
    d1, d0 = solve(net, X, M, ids, (a,)), solve(net, X, M, ids, (1,)); v1, v0 = solve(net, X, M, ids, (a,), d1)[0], solve(net, X, M, ids, (1,), d0)[0]; d = (d1 - d0)[:, :4].mean(1); g = float(torch.exp(.5 * torch.log(v1 / v0))[1, :, :4].mean()); r.append((d, g)); print(name, 'shift', [round(float(q), 3) for q in d], 'fine gain', round(g, 3))
e = r[0][0] - r[1][0]; ok = [('shift recovered within 10 % (against nothing planted)', abs(float(e[8:12].sum() / dep.sum()) - 1) < .1 and float((e - dep).abs().max()) < .01), (f'fine gain {GF} recovered within .03, after the correction: {1 + (r[0][1] / r[1][1] - 1) / BACK:.3f}', abs(1 + (r[0][1] / r[1][1] - 1) / BACK - GF) < .03)]; [print('PASS' if b else 'FAIL', a) for a, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
