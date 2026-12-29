"""Proxy diagnosis A2: can a small scratch network read real ink on other papyrus when it gets ALL real ink of its planting windows? Rules: RECIPE_A2.md. REAL only. Prints no score.
  a2.py calib DIR --filed ID --device mps --go G      training loss on cell 0A only -> DIR/runs/A2_STEPS.json (the step number of both networks; nothing is scored)
  a2.py level DIR ...                                 both networks at 100 %, 4 cells, seeds 1,2,3 (24 runs) -> DIR/runs/a2<NET>_A
  a2.py rise  DIR --net S|L ...                       25 % and 50 % for a network with a passing bin (24 runs)
Uses the frozen code/proxy files unchanged (md5s asserted): data, labels, network class, augmentation constants, inference, scorer, record format."""
import os, sys, json, math, time, zlib, queue, threading, argparse, pickle, types
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, f'{CODE}/proxy'); sys.path.insert(0, HERE)
import hashlib
FROZEN = {'proxy/px.py': '67bb90da11c0e5d52b5a8e9c57cb98b3', 'proxy/readers.py': 'dba16a6c5a4fd05a99eb4e6a24397843', 'proxy/run.py': '22f4e0f5bebe3b3cc0d75affe666d894', 'proxy/analyze.py': 'efe72f1f4416944f12092bbb2c3c4503', 'proxy_clean.py': 'a07e8b4a'}
for _f, _m in FROZEN.items(): assert hashlib.md5(open(f'{CODE}/{_f}', 'rb').read()).hexdigest().startswith(_m), f'{_f}: md5 changed'
import px, run
import numpy as np
NETS = dict(S=(24, 48, 72, 96), L=(44, 88, 132, 176)); AMOUNTS = (25, 50, 100); CAL = (1200, 2400, 4800); FLAT, BUDGET, EVAL_S, CHANCE, FLOOR = .05, 10800, 25, math.log(2), -(.95 * math.log(.95) + .05 * math.log(.05)); BLANKMIN = .5; OLD = '13da0e42a6d93b83e6d329ace31ad2f5'
def order(D, TU, segs, seed):
    """the planting windows in a seeded order, redrawn until the first quarter holds >= 3 letters of every bin (labels only). 25 % < 50 % < 100 % are prefixes."""
    W = [n for n in D.names if D.seg[n] in set(segs)]; q = math.ceil(.25 * len(W))
    for k in range(1000):
        o = [W[i] for i in np.random.default_rng([seed, 202, k]).permutation(len(W))]; tm = np.concatenate([TU[n]['tmed'] if TU[n] else np.zeros(0) for n in o[:q]]); c = np.bincount((tm >= px.CUTS[0]).astype(int) + (tm >= px.CUTS[1]), minlength=3)
        if (c >= 3).all(): return o
    raise AssertionError('no order found')
def part(o, amount): return o[:math.ceil(len(o) * amount / 100)]
class Pool:
    """every ink px of the given windows is labelled ink; blank as in the frozen recipe; rest ignored"""
    def __init__(s, D, TU, wins):
        s.w = wins; s.v = [D.V(n) for n in wins]; s.st = px.norm_stats(D, wins); s.lab = []; s.ink = [[], [], []]; s.spots = []
        for i, n in enumerate(wins):
            t, pap = D.T(n), D.P(n); l = np.full(t.shape, 255, np.uint8); l[px.allow_of(t, pap)] = 0; l[(t >= 128) & pap] = 1; s.lab.append(l); u = TU[n]
            if u:
                o = np.argsort(u['iu'], kind='stable'); cut = np.searchsorted(u['iu'][o], np.arange(1, u['n']))
                for m, j in zip(u['tmed'], np.split(u['ii'][o], cut)): s.ink[int(m >= px.CUTS[0]) + int(m >= px.CUTS[1])].append((i, j))
            C = lambda a: np.pad(a.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); g = np.arange(0, px.HW - px.TR + 1, 8); box = lambda c: c[np.ix_(g + px.TR, g + px.TR)] - c[np.ix_(g, g + px.TR)] - c[np.ix_(g + px.TR, g)] + c[np.ix_(g, g)]
            y, x = np.nonzero((box(C(l == 1)) == 0) & (box(C(l == 0)) >= BLANKMIN * px.TR ** 2)); s.spots.append(np.stack([np.full(len(y), i), g[y], g[x]], 1))
        s.spots = np.concatenate(s.spots); assert all(s.ink) and len(s.spots)
    def batch(s, rng):
        """8 crops centred (+- 16 px) on an ink px of a letter (bin by the mix, then letter, then px), 8 ink-free crops; augmentation as px.batch"""
        z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; X = np.empty((px.BP + px.BN, px.NL, px.TR, px.TR), np.float32); Y = np.empty((px.BP + px.BN, px.TR, px.TR), np.uint8)
        for j in range(px.BP + px.BN):
            u = rng.random(7); g, o, tl = rng.standard_normal(3) * .1
            if j < px.BP: L = s.ink[int(np.searchsorted(px.CMIX, u[0], 'right'))]; i, p = L[int(u[1] * len(L))]; a = int(p[int(u[2] * len(p))]); y, x = (int(np.clip(c - px.TR // 2 + int(q * 33) - 16, 0, px.HW - px.TR)) for c, q in zip(divmod(a, px.HW), u[3:5]))
            else: i, y, x = (int(q) for q in s.spots[int(u[1] * len(s.spots))])
            v = (s.v[i][:, y:y + px.TR, x:x + px.TR].astype(np.float32) - s.st[i][0]) / s.st[i][1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = s.lab[i][y:y + px.TR, x:x + px.TR]; k = int(u[5] * 4); v = np.rot90(v, k, axes=(1, 2)); l = np.rot90(l, k); X[j] = v[..., ::-1] if u[6] < .5 else v; Y[j] = l[..., ::-1] if u[6] < .5 else l
        return X, Y
def train(pool, net, seed, steps, device):
    """loss, optimiser and schedule of px.train; batches are made in one background thread (same order). -> network, mean training loss over the last 10 % of the steps"""
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng([seed, 4242]); m = px.build_net(NETS[net]).to(device).train(); opt = torch.optim.AdamW(m.parameters(), lr=px.LR, weight_decay=px.WD); Q = queue.Queue(4); stop = threading.Event()
    def feed():
        try:
            for _ in range(steps):
                b = pool.batch(rng)
                while not stop.is_set():
                    try: Q.put(b, timeout=1); break
                    except queue.Full: pass
                if stop.is_set(): return
        except BaseException as e: Q.put(e)
    threading.Thread(target=feed, daemon=True).start(); tail = []
    try:
        for k in range(steps):
            for g in opt.param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / steps)) + .01)
            b = Q.get()
            if isinstance(b, BaseException): raise b
            x, y = torch.from_numpy(b[0]).to(device), torch.from_numpy(b[1]).to(device); z = m(x); ink, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(z, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if k >= int(.9 * steps): tail.append(loss.detach())
            if k % 100 == 0 or k == steps - 1: assert math.isfinite(float(loss.detach())), 'loss not finite'; px.guard()
    finally: stop.set()
    return m.eval(), float(torch.stack(tail).mean())
class Reader:
    def __init__(s, D, net, device): s.D, s.net, s.dev = D, net, device
    def window(s, n): return px.infer(s.net, s.D.V(n), px.norm_stats(s.D, [n])[0], s.dev)
def score(rd, cell, P, D, TU, wins=None, limit=None):
    """the frozen run.evaluate. wins = None: the cell's test windows; else those windows (training windows), through a view that holds only them"""
    if wins is None: return run.evaluate(rd, cell, P, D, TU, {}, limit)[0]
    v = types.SimpleNamespace(names=list(wins), seg=D.seg); return run.evaluate(rd, cell, dict(P, split=dict(cells={cell: dict(test_segs=sorted({D.seg[n] for n in wins}))})), v, TU, {}, limit)[0]
def save(out, arm, cell, amount, seed, R, meta):
    R = dict(R, w_win=np.arange(len(R['wins']))); assert len(R['w_g']) == len(R['wins']) and R['u_win'].max() < len(R['wins'])
    for k in R:
        if k.startswith('e_'): assert k.rsplit('_', 1)[0] + '_win' in R, f'{k}: rows of planted crops need their window index (e_<family>_win)'
    p = f'{out}/{arm}__{cell}__n{amount}__s{seed}.npz'; np.savez_compressed(p + '.tmp.npz', meta=json.dumps(dict(meta, arm=arm, cell=cell, amount=amount, seed=seed)), **R); os.replace(p + '.tmp.npz', p)
def code(): return {n: px.md5f(f'{HERE}/{n}') for n in ('RECIPE_A2.md', 'a2.py', 'read_a2.py')} | FROZEN
def pick(C):
    """C = {net: {loss: {steps: tail loss}, ms: per step, sec}} -> step number per network. Flat = the longest run measured is < 5 % further on the way from chance (ln 2) to the floor set by the label smoothing"""
    o = {}; prog = lambda l: (CHANCE - l) / (CHANCE - FLOOR)
    for n, c in C.items(): N = next(a for a in CAL if prog(c['loss'][CAL[-1]]) - prog(c['loss'][a]) < FLAT); o[n] = dict(flat=N, steps=N, flattened=N < CAL[-1])
    tot = lambda: sum(c['sec'] for c in C.values()) + sum(12 * (o[n]['steps'] * C[n]['ms'] / 1000 + EVAL_S) for n in C)
    for n in ('L', 'S'):                                                                    #
        while tot() > BUDGET and o[n]['steps'] > CAL[0]: o[n]['steps'] -= 400
    for n in o: o[n]['cut_by_budget'] = o[n]['steps'] < o[n]['flat']
    return o, tot()
def main():
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['calib', 'repick', 'level', 'rise']); p.add_argument('dir'); p.add_argument('--net', choices=list(NETS)); p.add_argument('--filed'); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); a = p.parse_args()
    import torch
    torch.set_num_threads(4); assert a.filed and os.path.exists(f'{HERE}/RECIPE_A2.md'), 'REFUSED: file RECIPE_A2.md with the checker first (--filed ID)'; assert a.device == 'cpu' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'
    px.guards(); P = px.load_plan(a.dir); D = px.Data(); TU = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); SP = f'{a.dir}/runs/A2_STEPS.json'; cells = list(P['cells']); ts = lambda c, s: 1000 * s + zlib.crc32(c.encode()) % 997
    if a.cmd == 'repick':                                                                    # amendment 1: the same loss curves, read with the amended rule; trains and scores nothing
        O = f'{a.dir}/runs/A2_STEPS_v1.json'; assert px.md5f(O) == OLD and not os.path.exists(SP) and not any(x.startswith('A2_') and x not in ('A2_STEPS_v1.json',) for x in os.listdir(f'{a.dir}/runs')), 'REFUSED: not the filed curves, or A2 has already run'
        C = {n: dict(c, loss={int(k): v for k, v in c['loss'].items()}) for n, c in json.load(open(O))['curves'].items()}; o, tot = pick(C); json.dump(dict(curves=C, choice=o, planned_sec=tot, code=code(), amended_from=OLD), open(SP, 'w'), indent=1); print('steps', o, f'planned total {tot / 3600:.2f} h'); return
    if a.cmd == 'calib':
        assert not os.path.exists(SP), 'the step number is already fixed'; c = cells[0]; pool = Pool(D, TU, order(D, TU, P['split']['cells'][c]['plant_segs'], 90)); C = {}
        for n in NETS:
            C[n] = dict(loss={}); t0 = time.time()
            for N in CAL: t = time.time(); C[n]['loss'][N] = train(pool, n, ts(c, 90), N, a.device)[1]; C[n]['ms'] = 1000 * (time.time() - t) / N; print(f'calib {n} {N} steps: training loss {C[n]["loss"][N]:.4f}, {C[n]["ms"]:.0f} ms/step, footprint {px.guard():.1f} GB', flush=True)
            C[n]['sec'] = time.time() - t0
        o, tot = pick(C); json.dump(dict(curves=C, choice=o, planned_sec=tot, code=code()), open(SP, 'w'), indent=1); print('steps', o, f'planned total {tot / 3600:.2f} h'); return
    J = json.load(open(SP)); assert J['code'] == code(), 'code or recipe changed since the step number was fixed'; nets = list(NETS) if a.cmd == 'level' else [a.net]; am = (100,) if a.cmd == 'level' else (25, 50)
    if a.cmd == 'rise': assert a.net and json.load(open(f'{a.dir}/runs/A2_LEVEL.json'))[a.net], 'REFUSED: this network has no bin that passed at 100 %'
    for n in nets:
        out = f'{a.dir}/runs/a2{n}_A'; os.makedirs(out, exist_ok=True); N = J['choice'][n]['steps']
        for c in cells:
            q = P['split']['cells'][c]
            for s in (1, 2, 3):
                o = order(D, TU, q['plant_segs'], s); assert not {px.GROUP[D.seg[w]] for w in o} & {px.GROUP[x] for x in q['test_segs']}
                for k in am:
                    if all(os.path.exists(f'{out}/{r}__{c}__n{k}__s{s}.npz') for r in ('REAL', 'TRAINWIN')): continue
                    t = time.time(); W = part(o, k); net, loss = train(Pool(D, TU, W), n, ts(c, s), N, a.device); t1 = time.time(); rd = Reader(D, net, a.device); meta = dict(reader='A2', net=n, filed=a.filed, plan=P['md5'], code=code(), steps=N, train_loss=loss, n_windows=len(W), device=a.device, sec=t1 - t)
                    save(out, 'REAL', c, k, s, score(rd, c, P, D, TU), meta); save(out, 'TRAINWIN', c, k, s, score(rd, c, P, D, TU, part(o, 25)), meta); print(f'{n} {c} {k} % s{s}: {len(W)} windows, train {t1 - t:.0f} s, scoring {time.time() - t1:.0f} s, footprint {px.guard():.1f} GB', flush=True)
if __name__ == '__main__': main()
