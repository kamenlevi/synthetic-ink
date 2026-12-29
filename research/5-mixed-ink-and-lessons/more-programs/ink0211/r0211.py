"""lab ink0211 r0211.py: THE 0211 PAINT and the short training of a reader for PHerc 0211. RECIPE_0211.md, step 3. It opens no scored letter and no 0211 px; it makes no map.
Start: a finished public reader T3__MB__0B__s511-513 (real 0139 / 0814 letters and 0500P2 bare crops, no Paris 4 ink). A step = 32 crops: the painter lab's 16 real crops as they are + 8 painted pairs on bare 0139 papyrus of cell 0B's TRAINING windows.
Papyrus: as it is, or made like 0211's (hostx.py, setting C: sheet 58 -> 40 um, next sheet's rise .16 -> .36, texture x .57; tuned on bare papyrus only).
Arms (all share crops, outlines, places, draws): BOTH = 4 pairs with 0139's look, 4 with Paris 4's, papyrus as it is | BOTH_H = the same ink (the same grey change, px by px) on 0211-like papyrus; so Paris 4's grain doesn't shrink with the papyrus's weaker texture (the checker's note, 01:57) | DARK_H = BOTH_H with every second pair's brightness turned round (ink darker than papyrus) | NONE_H = 0211-like papyrus, unpainted, both places labelled bare.
  r0211.py hosts | build N OUT.npz | train START K DEV OUT"""
import os, sys, json, math, time, hashlib
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code')
import swap as S, hostx as X, numpy as np, cv2; Q, F, NP = S.Q, S.F, S.NP; ARMS = ('BOTH', 'BOTH_H', 'DARK_H', 'NONE_H'); LS = 'S', '879cb08efdfb05ea949c898c3139757b'; HX = dict(dz=1.55, tex=.4, nxt=.2); SD = f'{H}/looks/HOSTS_0211LIKE.json'; S.MD['S'] = LS[1]
PUB = lambda s: f"{F}/data/pod_out/{Q.PUB[s][0]}/out/T3__MB__0B__s{s}.pt"
def turned(V, c): return X.hostx(V, c, **HX)[0]
def dark(P, B):                                                     # brightness turned round: the change's smooth part (blur 2 px, layer by layer) gets the other sign, the fine detail stays
    D = P.astype(np.float32) - B; m = np.stack([cv2.GaussianBlur(d, (0, 0), 2.) for d in D]); return np.where(B > 0, np.clip(np.rint(B + D - 2 * m), 1, 255), 0).astype(np.uint8)
def world(seed):
    R2, px, a2, torch = Q.frozen(); import argparse; a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main'); sp = json.load(open(a.split)); c0 = sp['cells']['0B']; D, TU, W, src, _ = R2.T3.world(a, px, a2, '0B', seed, sp, False); real = R2.T3.pool('RP', a2, px, D, TU, W, '0B', seed, src, None); assert set(real.w) <= set(c0['train']) and not set(real.w) & set(c0['test']); return R2, px, a2, torch, D, TU, real
class Mix(S.Mix):
    def __init__(s, seed, px, D, TU, real):
        S.STARTS['0B'] = ('0B', seed, ''); S.LOOK['0B'] = 'S'; super().__init__('0B', px, D, TU, real); s.hs = {n: tuple(v) for n, v in json.load(open(SD))['windows'].items()}; assert json.load(open(SD))['setting'] == HX; s.h = s.h[np.array([real.w[i] in s.hs for i in s.h[:, 0]])]
    def at(s, k):
        XR, Y = s.real.at(k); n = s.px.TR; z = np.linspace(-1, 1, s.px.NL, dtype=np.float32)[:, None, None]; O = {a: (np.empty((2 * NP, 17, n, n), np.float32), np.full((2 * NP, n, n), 255, np.uint8)) for a in ARMS}
        for j in range(NP):
            B, K, i, r = s.pair(k, j); g, o, tl = r.standard_normal(3) * .1; q, f = int(r.integers(4)), r.random() < .5; seed = int(r.integers(2 ** 31)); st = s.real.st[i]; c, a, b = s.hs[s.real.w[i]]; Hh = turned(np.pad(B, ((0, 0), (48, 48), (48, 48)), 'reflect'), c)[:, 48:-48, 48:-48]; lk = 'S' if j < NP // 2 else 'P4'
            for v in (0, 1):
                P = S.paint(K[v], B, seed + v, lk); PH = np.where(Hh > 0, np.clip(Hh.astype(np.int16) + P - B, 1, 255), 0).astype(np.uint8); V4 = dict(BOTH=(P, st), BOTH_H=(PH, (a, b)), DARK_H=(dark(PH, Hh) if j % 2 else PH, (a, b)), NONE_H=(Hh, (a, b)))
                for nm, (V, t) in V4.items():
                    V = (V.astype(np.float32) - t[0]) / t[1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = O[nm][1][2 * j + v]; l[K[0] | K[1]] = 0
                    if nm != 'NONE_H': l[K[v]] = 1
                    V, l = np.rot90(V, q, axes=(1, 2)), np.rot90(l, q); O[nm][0][2 * j + v], O[nm][1][2 * j + v] = (V[..., ::-1], l[..., ::-1]) if f else (V, l.copy())
        return np.concatenate([XR] + [O[a][0] for a in ARMS]), np.concatenate([Y] + [O[a][1] for a in ARMS])
SLOT = {a: list(range(16)) + list(range(16 + 16 * i, 32 + 16 * i)) for i, a in enumerate(ARMS)}
def hosts():
    """per 0139 training window of 0B: the sheet's middle layer, and median / IQR of the changed papyrus"""
    R2, px, a2, torch = Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; o = {}
    for w in sorted(x for x in C['train'] if '_0139_' in x):
        assert w not in C['test']; V, P = np.asarray(D.V(w)), np.asarray(D.P(w)); p = V[:, ::4, ::4][:, P[::4, ::4]].mean(1); c = 2 + int(p[2:13].argmax()) + .5; v = turned(V, c)[:, ::8, ::8][:, P[::8, ::8]]; a, m, b = np.percentile(v, [25, 50, 75]); o[w] = [c, float(m), float(max(b - a, 1))]
    json.dump(dict(setting=HX, code=X.__doc__[:40], windows=o), open(SD, 'w'), indent=1); print('windows', len(o), 'middle layers', sorted(v[0] for v in o.values())[::10])
def build(n, out):
    R2, px, a2, torch, D, TU, real = world(511); m = Mix(511, px, D, TU, real); print('outlines', len(m.o), 'host spots', len(m.h), 'windows', len({int(i) for i in m.h[:, 0]})); t0 = time.time(); Z = [m.at(k) for k in range(int(n))]; print(f'{(time.time() - t0) / int(n):.1f} s a batch'); XX, YY = np.stack([z[0] for z in Z]), np.stack([z[1] for z in Z]); np.savez(out, x=XX[:, 16:].astype(np.float16), y=YY[:, 16:])
    for nm in ARMS[:3]:
        s = [i - 16 for i in SLOT[nm][16:]]; b = [i - 16 for i in SLOT['NONE_H'][16:]] if nm != 'BOTH' else None; x, y = XX[:, 16:][:, s], YY[:, 16:][:, s]
        for lk, half in (('0139 look', range(8)), ('Paris 4 look', range(8, 16))): d = [np.array([x[k, i][l][y[k, i] == 1].mean() - x[k, i][l][y[k, i] == 0].mean() for l in range(17)]) for k in range(len(x)) for i in half if (y[k, i] == 1).any() and (y[k, i] == 0).any()]; print(f'{nm:7s} {lk:12s} painted letter minus the empty place, by layer, in IQRs', np.mean(d, 0).round(2).tolist())
    assert (YY[:, 16:][:, [i - 16 for i in SLOT['NONE_H'][16:]]] != 1).all(); print('BUILD OK')
def train(seed, K, DEV, out):
    seed, K = int(seed), int(K); os.makedirs(out, exist_ok=True); tag = lambda a: f'{out}/{a}_p{seed}'
    if all(os.path.exists(tag(a) + '.json') for a in ARMS): print('done already', seed); return
    R2, px, a2, torch, D, TU, real = world(seed); import torch.nn.functional as F_; mix = Mix(seed, px, D, TU, real); feed = R2.C.Ahead(mix, int(os.environ.get('HELP', '4')), K); N, O, tail = {}, {}, {a: [] for a in ARMS}
    if DEV == 'mps': torch.mps.set_per_process_memory_fraction(.25)
    for a in ARMS: n = Q.reader(seed, px, a2, torch).to(DEV); n.train(); [p.requires_grad_(False) for p in n.stem.parameters()]; N[a] = n; O[a] = torch.optim.AdamW(n.body.parameters(), lr=px.LR, weight_decay=px.WD)
    look = {a: [] for a in ARMS}; stem = N['BOTH'].stem; t0 = time.time(); sums = hashlib.md5()
    for k in range(K):
        X_, Y = feed.batch(None); sums.update(np.ascontiguousarray(X_[::7]).tobytes()); x, y = torch.from_numpy(np.ascontiguousarray(X_)).to(DEV), torch.from_numpy(np.ascontiguousarray(Y)).to(DEV)
        with torch.no_grad(): h = torch.cat([stem(x[j:j + 8, None]) for j in range(0, len(x), 8)])
        for a in ARMS:
            for g in O[a].param_groups: g['lr'] = px.LR * (min(1, (k + 1) / px.WARM) * .5 * (1 + math.cos(math.pi * k / K)) + .01)
            j = torch.tensor(SLOT[a], device=DEV); u_ = N[a].body(h[j]); l = S.loss_of(a, u_, y[j], F_, px.SMOOTH); look[a].append([float(S.loss_of(a, u_[q].detach(), y[j][q], F_, px.SMOOTH)) for q in (slice(16, 24), slice(24, 32))]) if k % 25 == 24 or k == 0 else None; O[a].zero_grad(set_to_none=True); l.backward(); O[a].step()
            if k >= int(.9 * K): tail[a].append(l.detach())
        if k % 50 == 49 or k in (0, K - 1): print(seed, k + 1, f'{(time.time() - t0) / (k + 1):.2f} s a step', flush=True)
    for a in ARMS:
        v = float(torch.stack(tail[a]).mean()); assert math.isfinite(v); torch.save({q: u.cpu() for q, u in N[a].state_dict().items()}, tag(a) + '.pt'); json.dump(dict(arm=a, start=seed, K=K, device=DEV, batches=sums.hexdigest(), weights=S.md5f(tag(a) + '.pt'), code=S.md5f(os.path.abspath(__file__)), swap=S.md5f(S.__file__), hostx=S.md5f(X.__file__), look=LS, setting=HX, loss=v, loss_by_look=dict(every=25, order=['0139 look', 'Paris 4 look'], values=look[a])), open(tag(a) + '.json', 'w'), indent=1)
    print('painted slots, loss 0139 look / Paris 4 look, last quarter:', {a: np.mean(look[a][-max(len(look[a]) // 4, 1):], 0).round(3).tolist() for a in ARMS})
    print('TRAIN DONE', seed, f'{time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__': {'hosts': hosts, 'build': build, 'train': train}[sys.argv[1]](*sys.argv[2:])
