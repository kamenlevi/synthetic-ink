"""v4 learnability gate (PLAN_V4_GATE.md): small 2D readers trained on ONE kind of ink each, all with the place-free cutter (cutter.py). Painted kinds, same letters and bare spots:
W today's paint (A's laws) | S the same with the strength of real ink, per scroll (V2.json: 0139 .170 +- .085; 0814 at the upper end of what was measured, .068 +- .034) | B S + soft edge from the rim (screen_le.py) + letters drawn by size | R real ink of the same source windows (positive control)

       gate4.py read  PACK SPLIT3 INKROOT OUT LIST_ea1 RESULT.json [--n CROPS] [--dry]      the one reading; refuses unless all runs are there"""
import argparse, glob, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, screen2d as S, screen_le as E, cutter as C, diag_ct as Q1, stem3; A, M = S.A, S.M
#
ARMS = dict(W=(0, 0, 0), S=(1, 0, 0), B=(1, 1, 2), R=None); SEEDS = {'0B': tuple(range(71, 78)), '1B': tuple(range(81, 88))}; STEPS = 19200; UNIT = 'e86df84be059ccf3b7feed08273bd655'; STRONG = float(os.environ.get('G4_DRY_STRONG', 1))          # rehearsal only: paint far stronger than ink, to see that the gate can say LEARNED
DRYSET = os.environ.get('G4_DRY_SET')          # rehearsal only, e.g. WR:2 = arms W and R, 2 seeds a cell
if DRYSET: ARMS = {a: ARMS[a] for a in DRYSET.split(':')[0]}; SEEDS = {c: s[:int(DRYSET.split(':')[1])] for c, s in SEEDS.items()}
class Ink(E.Ink):
    def __init__(s, d, c, data, D, *a):
        super().__init__(d, c, data, D, *a); px = A.frozen()[1]; e = os.environ['LE_DIALS']; assert A.md5f(f'{e}/unit.npy') == UNIT, 'REFUSED: other weights'; s.q0 = Q1.lean(np.load(f'{e}/unit.npy'))[0]; s.iqr = {w: float(px.norm_stats(D, [w])[0][1]) for w in set(s.w)}; s.plain_by = s.by; s.kind = (0, 0, 0)
    def level(s, i, e): m, k = (np.unpackbits(q[i]).reshape(160, 160).astype(bool) for q in (s.M, s.K)); return float((s.q0 @ e)[k[m]].mean() / s.iqr[s.w[i]])
    def use(s, r, mix, cm):
        i, e, k, f = M.Ink.use(s, r, mix, cm); g = np.random.default_rng([2717, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)])
        if s.kind[0]: v = s.V['S'][s.sc[i]]; t = max(v['t'] + v['ts'] * g.standard_normal(), s.V['floor']); e = np.asarray(e) * np.clip(t / max(s.level(i, e), 1e-2), 0, 12)
        e = np.asarray(e) * STRONG
        if s.kind[1]: e = s.soft(i, e, g)
        return i, e, k, f
def code(): return {f: A.md5f(f'{H}/{f}') for f in ('gate4.py', 'cutter.py', 'screen_le.py', 'screen2d.py', 'diag_ct.py')} | M.code() | {'V2.json': E.V2, 'unit.npy': UNIT}
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    if arm == 'R': return C.make(a2, px, D, TU, W, seed, src=src)
    ink.by = ink.plain_by; ink.kind = ARMS[arm]; return C.make(a2, px, D, TU, W, seed, ink=ink, power=ARMS[arm][2])
def world(a, px, a2, c, split, root, sp, seed): D = A.Data(a, int(c[0])); TU = A.units(px, D, D.names); w = sp['cells'][c]; return D, TU, a2.order(D, TU, {D.seg[n] for n in w['train']}, seed), S.sources(D, f'{root}/ink_{c}', c, w['train']), Ink(f'{root}/ink_{c}', c, a, D, A.md5f(split), False)
def train(a):
    cg5, px, a2, run = A.frozen(); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); DEV = torch.cuda.get_device_name if a.device == 'cuda' else (lambda i: a.device); assert a.dry or a.steps == STEPS and STRONG == 1 and not DRYSET, 'REFUSED: not the filed length or strength'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; os.makedirs(a.out, exist_ok=True); sp = json.load(open(a.split)); last = None
    for q in a.x[0].split(','):
        arm, c, s = q.split(':'); s = int(s); assert arm in ARMS and (a.dry or s in SEEDS[c]); nm = f'G4__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'
        if os.path.exists(f + '.json'): print('done already', nm); continue
        D, TU, W, src, ink = last[1] if last and last[0] == (c, s) else world(a.pack, px, a2, c, a.split, a.ink, sp, s); last = ((c, s), (D, TU, W, src, ink)); p = pool(arm, a2, px, D, TU, W, M.ts(c, s), ink, src); p = C.Ahead(p, a.helpers, a.steps) if a.helpers else p; t = time.time(); m, loss = a2.train(p, 'S', M.ts(c, s), a.steps, a.device); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt'); json.dump(dict(arm=arm, cell=c, seed=s, steps=a.steps, dry=a.dry, train_loss=loss, sec=time.time() - t, code=code(), weights=A.md5f(f + '.pt'), split=A.md5f(a.split), device=a.device, gpu=DEV(0), torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), helpers=a.helpers), open(f + '.tmp', 'w')); os.replace(f + '.tmp', f + '.json'); print(f'TRAINED {nm}: {time.time() - t:.0f} s', flush=True)
def auc(p, y): from scipy.stats import rankdata; a, b = p[y == 1], p[y == 0]; r = rankdata(np.concatenate([a, b])); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def add(V, G):
    """V[cell] = (seeds, crops), G[cell] = place of each crop -> mean over cells, half-width (places + seeds, each its own t), runs"""
    from scipy import stats; v = np.mean([x.mean() for x in V]); vp = vs = 0; dp = 0; n = len(V); B = []
    for x, g in zip(V, G):
        u = x.mean(0); g = np.unique(g, return_inverse=True)[1]; k = g.max() + 1; w = np.random.default_rng(4).integers(0, k, (2000, k)); s, c = np.bincount(g, u), np.bincount(g); e = c.sum() ** 2 / (c ** 2).sum(); vp += (s[w].sum(1) / c[w].sum(1)).var() * e / (e - 1) / n ** 2; dp += e - 1; vs += x.mean(1).var(ddof=1) / len(x) / n ** 2
    return float(v), float((stats.t.ppf(.975, dp) ** 2 * vp + stats.t.ppf(.975, sum(len(x) - 1 for x in V)) ** 2 * vs) ** .5)
def read(a):
    assert a.dry or STRONG == 1 and not DRYSET, 'REFUSED: rehearsal settings'; w = open(a.filed).read().split() if a.filed else []; assert a.dry or len(w) == 4 and w[0] == 'COUNT' and w[2] == 'VENUE' and 3 <= int(w[1]) <= 7, 'REFUSED: no filed line (COUNT 7 VENUE mps)'; k = int(w[1]) if w else len(SEEDS['0B']); print('filed line:', ' '.join(w) or 'none, rehearsal', A.md5f(a.filed) if a.filed else ''); globals()['SEEDS'] = {c: s[:k] for c, s in SEEDS.items()}; cg5, px, a2, run = A.frozen(); import torch; torch.set_num_threads(4); cv2.setNumThreads(1); sel, out = a.x; assert not os.path.exists(out), 'REFUSED: already read'; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; want = {f'G4__{r}__{c}__s{s}' for r in ARMS for c in SEEDS for s in SEEDS[c]}; F = {n: f'{a.out}/{n}' for n in want}; miss = [n for n in want if not os.path.exists(F[n] + '.json')]; assert not miss, f'REFUSED: {len(miss)} runs missing, nothing opened'; J = {n: json.load(open(f + '.json')) for n, f in F.items()}; assert all(j['code'] == code() and j['dry'] == a.dry and (a.dry or j['steps'] == STEPS) and A.md5f(F[n] + '.pt') == j['weights'] and (not w or j['device'] == w[3] and (w[3] != 'cuda' or '4090' in j['gpu'])) for n, j in J.items()), 'REFUSED: other code, length, venue or weights'
    sp = json.load(open(a.split)); X = {c: world(a.pack, px, a2, c, a.split, a.ink, sp, 1) for c in SEEDS}; T = {}; n = a.n; seg = {}
    for c, (D, TU, W, src, ink) in X.items():
        for arm in 'WSB': p = pool(arm, a2, px, D, TU, W, 1, ink, src); T[arm, c] = [p.one(np.random.default_rng([9393, int(c[0]), j])) for j in range(n)]
        q = M.pool_of(a2, px, D, TU, W, 'SO', 1, [ink, setattr(ink, 'by', ink.plain_by), setattr(ink, 'kind', (0, 0, 0))][0]); T['old', c] = np.concatenate([np.asarray(q.batch(np.random.default_rng([6, b]))[1])[:8] for b in range(-(-n // 8))]); T['blank', c] = np.concatenate([p.batch(np.random.default_rng([5, b]))[0][8:] for b in range(-(-n // 8))])[:n].copy(); seg |= D.seg
    JS = S.real3.sel(sel) if not a.dry else json.load(open(sel)); Z = S.Sel(a.pack, JS); p = C.make(a2, px, Z, A.units(px, Z, Z.names), list(Z.names), 1, src=list(Z.names)); T['real'] = [p.one(np.random.default_rng([9394, j])) for j in range(n)]; seg |= Z.seg; pl = lambda L: np.array([seg[q[3][0]] for q in L]); U = {}
    def go(m, L, k=0): return np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k] if isinstance(q, tuple) else q) for q in L[b:b + 16]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 16)])
    for nm, j in J.items():
        m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(F[nm] + '.pt', map_location='cpu')); m = m.to(a.device).eval(); c, o = j['cell'], [d for d in SEEDS if d != j['cell']][0]; kind = 'B' if j['arm'] == 'R' else j['arm']
        with torch.no_grad():
            bl = go(m, T['blank', o]); mp = bl.mean(0); f = lambda L: np.array([auc(x, q[1]) - auc(y, q[1]) for x, y, q in zip(go(m, L, 0), go(m, L, 2), L)]); U[nm] = dict(own=f(T[kind, c]), other=f(T[kind, o]), real=np.array([auc(x, q[1]) - auc(b, q[1]) for x, b, q in zip(go(m, T['real']), bl, T['real'])]), place=float(np.mean([auc(mp, q[1]) for q in T[kind, o]])), loss=j['train_loss'], habit=float(np.mean([auc(mp[y != 255], y[y != 255]) for y in T['old', o] if (y == 1).any() and (y == 0).any()])))
    R = {}; get = lambda arm, k: [np.stack([U[f'G4__{arm}__{c}__s{s}'][k] for s in SEEDS[c]]) for c in SEEDS]; oth = {'0B': '1B', '1B': '0B'}; ok = {}
    print(f'V4 LEARNABILITY GATE{" (DRY)" if a.dry else ""}, {len(SEEDS["0B"])} seeds a cell. Diagnosis on painted crops, not a result. Gain = AUC with ink minus AUC of the same crops without it; {n} place-free crops; ranges 95 %, places and seeds.')
    for arm in ARMS:
        k = 'B' if arm == 'R' else arm; h = {q: add(get(arm, q), [pl(T[k, c if q == 'own' else oth[c]]) if q != 'real' else pl(T['real']) for c in SEEDS]) for q in ('own', 'other', 'real')}; loss = {c: float(np.mean([U[f'G4__{arm}__{c}__s{s}']['loss'] for s in SEEDS[c]])) for c in SEEDS}; place = [U[f'G4__{arm}__{c}__s{s}']['place'] for c in SEEDS for s in SEEDS[c]]; habit = [U[f'G4__{arm}__{c}__s{s}']['habit'] for c in SEEDS for s in SEEDS[c]]; R[arm] = dict(gain=h, loss=loss, place=place, habit=habit, per_cell={c: {q: float(get(arm, q)[i].mean()) for q in h} for i, c in enumerate(SEEDS)})
        w = ''; v, e = h['other']
        if arm != 'R': w = 'LEARNED' if v - e > .05 else 'TOO HARD TO LEARN' if v < .05 or v - e <= 0 else 'OPEN: not shown learnable at this power'; R[arm]['word'] = w
        g = lambda z: f'{z[0]:+.3f} [{z[0] - z[1]:+.3f}, {z[0] + z[1]:+.3f}]'; print(f"{arm}: held-out paint {g(h['other'])} {w} | letters it trained on {g(h['own'])} | real tuning letters (report-only) {g(h['real'])} | training loss {loss['0B']:.3f} / {loss['1B']:.3f} | report-only, its answers to blank papyrus read the place-free labels {min(place):.2f}-{max(place):.2f}, the old centred labels {min(habit):.2f}-{max(habit):.2f}")
        print('     by cell, report-only: ' + '; '.join(f'{c} held-out paint {g(add([get(arm, "other")[i]], [pl(T[k, oth[c]])]))}, own {g(add([get(arm, "own")[i]], [pl(T[k, c])]))}' for i, c in enumerate(SEEDS)))
        if arm != 'R':
            for sc in sorted({q[3][2] for c in SEEDS for q in T[k, c]}):
                z = []; gg = []
                for c in SEEDS:
                    ix = np.array([q[3][2] == sc for q in T[k, oth[c]]]); gr = pl(T[k, oth[c]])[ix]
                    if len(set(gr)) >= 10: z.append(np.stack([U[f'G4__{arm}__{c}__s{s}']['other'][ix] for s in SEEDS[c]])); gg.append(gr)
                print(f'     held-out paint {sc}: ' + (g(add(z, gg)) if z else 'too few places') + f' ({len(z)} cells)')
    fit = {arm: R[arm]['gain']['own'][0] - R[arm]['gain']['own'][1] > .05 for arm in 'WSB' if arm in ARMS}; print('Fitted (lower end on the letters it trained on above +.05):', fit); use = max(R['R']['loss'].values()) <= .60; print('GATE' if use else "NOT USABLE: real ink's own training loss stays near chance. GATE", {arm: ('PASS' if min(v['other'] for v in R[arm]['per_cell'].values()) >= .05 else 'PASS, learned in ' + max(SEEDS, key=lambda c: R[arm]['per_cell'][c]['other']) + ' only') if R[arm]['word'] == 'LEARNED' and fit[arm] else 'NO PASS: ' + R[arm]['word'] + ('' if fit[arm] else ', not fitted') for arm in ('SB' if not a.dry else 'WSB') if arm in ARMS}, '| W is a diagnosis: its paint on 0814 can be stronger than real ink, so it never goes on. S and B: paint on 0814 at the upper end of its unresolved ink strength.')
    print('Every arm TOO HARD TO LEARN: the paint itself is the problem.' if all(R[x]['word'] == 'TOO HARD TO LEARN' for x in R if x != 'R') else "Not every arm is TOO HARD TO LEARN, so this gate can't say that the paint itself is the problem.")
    json.dump(dict(R=R, fit=fit, seeds=SEEDS, crops=n, code=code()), open(out, 'w'), indent=1, default=float)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['train', 'read']); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('x', nargs='+'); p.add_argument('--steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--helpers', type=int, default=0); p.add_argument('--filed', help='file with one line: COUNT 7 VENUE mps (or cuda); its md5 is in the release line'); p.add_argument('--dry', action='store_true'); a = p.parse_args(); globals()[a.cmd](a)
