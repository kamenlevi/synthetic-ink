"""
  build.py split-cgen OUT.json            the cgen split from its FOLDS.json: gen = fold f, the groups of fold 1 - f halved, each half planted once and tested once (4 cells)
  build.py split-lists OUT.json --name X --gen a,b --plant c,d --test e,f [--forbid g,h]     one cell from plain segment lists (more cells: write the JSON by hand, px.check_split)
  build.py plan SPLIT.json                crop plan -> data/proxy/<split name>/PLAN.json
  build.py transplant NULL|INK|EVAL DIR [--cells ..] [--limit N --out D]     sets of the old transplant family 'tp' with code/frozen/gen_9a29850a.py: NULL_tp, SYN_tp, and EVAL_tp = its null on TEST windows
Plan item = (component, untouched host spot, crop offset); REAL uses the component in its own place, every family paints the host spot, the negatives are the host spots untouched."""
import os, sys, json, argparse, pickle, zlib, collections, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px
import numpy as np
MAXD, NEVAL, SEED, NMAX = 256, (64, 24, 8), 'PROXY-20261215', 320
crc = lambda s: zlib.crc32(f'{SEED}|{s}'.encode()); seg_of = lambda w: w.split('_W')[0].split('_')[-1]
def truth(D):
    p = f'{px.OUT}/units.pkl'
    if not os.path.exists(p): U = px.us(); pickle.dump({n: px.truth_units(U, px.make_win(U, D.T(n), D.P(n))) for n in D.names}, open(p, 'wb'))
    return pickle.load(open(p, 'rb'))
def bank():
    c = json.load(open(px.CFG['TWIN'])); p = f"{c['bank']}/INDEX.json"; assert px.md5f(p) == c['bank_index_md5']; I = json.load(open(p)); return I, [q for q in I['items'] if max(q['h'], q['w']) <= MAXD], c['bank_index_md5']
def split_cgen(out):
    """halves = the division of a fold's overlap groups that best balances windows, scorer units per bin and bank components per bin; both halves get every scroll that has >= 2 groups there; >= 5 groups each"""
    spl, _ = px.guards(); D = px.Data(); T = truth(D); _, items, _ = bank(); J = json.load(open(f'{px.PK}/FOLDS.json')); FS = J['fold_of_segment']; cells = {}; info = {}; st = lambda t: int(t >= px.CUTS[0]) + int(t >= px.CUTS[1])
    for f in (0, 1):
        gs = sorted(g for g, ss in px.GROUPS.items() if FS[ss[0]] == f); n = len(gs); V = np.zeros((n, 7)); sc = np.array([g.split('|')[0] for g in gs])
        for w in D.names:
            if FS[D.seg[w]] != f: continue
            g = gs.index(px.GROUP[D.seg[w]]); V[g, 0] += 1
            for t in (T[w]['tmed'] if T[w] else []): V[g, 1 + st(t)] += 1
        for q in items:
            if FS[q['seg']] == f: V[gs.index(px.GROUP[q['seg']]), 4 + px.BINS.index(q['strength'])] += 1
        A = ((np.arange(2 ** (n - 1))[:, None] >> np.arange(n)) & 1).astype(float); k = A.sum(1); ok = (k >= 5) & (n - k >= 5)
        for a, g in enumerate(gs):                                                          # even small measured overlaps inside a fold stay in one half
            for s in px.GROUPS[g]:
                for o in (spl[s].get('overlaps') or {}):
                    if o in px.GROUP and px.GROUP[o] in gs: ok &= A[:, a] == A[:, gs.index(px.GROUP[o])]
        for s in set(sc):
            m = sc == s
            if m.sum() > 1: ok &= (A[:, m].sum(1) >= 1) & (A[:, m].sum(1) < m.sum())
        cost = np.where(ok, np.abs((A @ V) / V.sum(0) - .5).sum(1), 99); b = int(np.argmin(cost)); assert cost[b] < 99; H = [[s for g, x in zip(gs, A[b]) if x == h for s in px.GROUPS[g]] for h in (0, 1)]; gen = sorted(s for s in FS if FS[s] == 1 - f)
        for h in (0, 1): cells[f'{f}{"AB"[h]}'] = dict(gen_segs=gen, plant_segs=sorted(H[h]), test_segs=sorted(H[1 - h])); info[f'half {f}{"AB"[h]}'] = dict(zip(('groups', 'windows', 'units_faint', 'units_mid', 'units_strong', 'comps_faint', 'comps_mid', 'comps_strong'), [int((A[b] == h).sum())] + [int(x) for x in V[A[b] == h].sum(0)]))
    sp = dict(name='cgen4', doc='cell = the half planted on (and used for REAL training ink); tested on the other half of the same cgen fold; painted by the cgen model of the other fold', folds_md5=px.md5f(f'{px.PK}/FOLDS.json'), info=info, cells=cells, forbidden_segs=[])
    sp['small_overlaps'] = px.check_split(sp, spl); json.dump(sp, open(out, 'w'), indent=1); print(json.dumps(info, indent=0)); print('overlaps < 5 % across a border:', sp['small_overlaps'])
class Hosts:
    def __init__(s, D, segs):
        s.D = D; s.w = [n for n in D.names if D.seg[n] in segs]; s.al = {n: D.A(n) for n in s.w}; s.pap = {n: D.P(n) for n in s.w}; p = np.array([s.al[n].mean() for n in s.w]) ** 2; s.p = p / p.sum()
    def find(s, dil, oy, ox, rng, tries=3000):
        h, w = dil.shape; ys, xs = np.nonzero(dil); sub = np.arange(0, len(ys), 29); a0, a1 = max(1, -oy), min(px.HW - h - 1, px.HW - px.CR - oy); b0, b1 = max(1, -ox), min(px.HW - w - 1, px.HW - px.CR - ox)
        if a1 <= a0 or b1 <= b0: return None
        for _ in range(tries):
            n = s.w[int(rng.choice(len(s.w), p=s.p))]; y, x = int(rng.integers(a0, a1)), int(rng.integers(b0, b1)); A = s.al[n]
            if A[y + ys[sub], x + xs[sub]].all() and A[y + ys, x + xs].all() and s.pap[n][y + oy:y + oy + px.CR, x + ox:x + ox + px.CR].mean() > .9: return n, y, x
        return None
def plan(path):
    _, man = px.guards(); sp = json.load(open(path)); px.check_split(sp); d = f"{px.OUT}/{sp['name']}"; os.makedirs(d, exist_ok=True)
    for n, v in man['files'].items(): assert px.md5f(f'{px.PK}/{n}') == v['md5'], n
    D = px.Data(); truth(D); I, items, bm = bank(); P = dict(split=sp, seed=SEED, npz_dir=I['npz_dir'], bank_index_md5=bm, pack_manifest_md5=px.md5f(f'{px.PK}/MANIFEST.json'), cells={})
    for c, q_ in sp['cells'].items():
        C = dict(dropped=collections.Counter())
        for key, segs, cap in (('items', set(q_['plant_segs']), None), ('eval', set(q_['test_segs']), NEVAL)):
            H = Hosts(D, segs); out = []; cnt = collections.Counter(); pool = sorted((q for q in items if q['seg'] in segs), key=lambda q: crc(f"{key}|{q['name']}"))
            for q in pool:
                if cap and cnt[q['strength']] >= cap[px.BINS.index(q['strength'])]: continue
                rng = np.random.default_rng(crc(f"{key}|geo|{q['name']}")); src = seg_of(I['source'][q['name']]['win'])
                with np.load(f"{I['npz_dir']}/{q['name']}.npz") as z: m, dil, y0, x0 = z['mask'], z['dil'].astype(bool), int(z['y0']), int(z['x0'])
                h, w = m.shape; ys, xs = np.nonzero(m); k = int(rng.integers(len(ys))); cy, cx = (h // 2, w // 2) if max(h, w) <= px.CR - 40 else (int(ys[k]), int(xs[k]))        # centred if it fits, else around a random ink px; +- 16
                oy = int(np.clip(y0 + cy - px.CR // 2 + rng.integers(-16, 17), 0, px.HW - px.CR)) - y0; ox = int(np.clip(x0 + cx - px.CR // 2 + rng.integers(-16, 17), 0, px.HW - px.CR)) - x0
                if m[max(0, oy):oy + px.CR, max(0, ox):ox + px.CR].sum() < 60: C['dropped'][f"{key}|{q['strength']}|no ink in crop"] += 1; continue
                r = H.find(dil, oy, ox, rng)
                if r is None: C['dropped'][f"{key}|{q['strength']}|no blank host"] += 1; continue
                out.append(dict(name=q['name'], seg=q['seg'], win=q['win'], src_seg=src, strength=q['strength'], tmed=q['tmed'], npx=q['npx'], y0=y0, x0=x0, oy=oy, ox=ox, host=r[0], host_seg=D.seg[r[0]], hy0=r[1], hx0=r[2])); cnt[q['strength']] += 1
            C[key] = sorted(out, key=lambda q: q['name'])
        C['counts'] = {k: [sum(q['strength'] == b for q in C[k]) for b in px.BINS] for k in ('items', 'eval')}; C['dropped'] = dict(C['dropped']); P['cells'][c] = C; print(c, C['counts'], C['dropped'], flush=True)
    mn = [min(C['counts']['items'][j] for C in P['cells'].values()) for j in range(3)]; s, m = mn[2] // 4 * 4, mn[1] // 4 * 4; P['quota4'] = [min(mn[0], NMAX - s - m) // 4 * 4, m, s]; P['N4'] = sum(P['quota4'])
    for C in P['cells'].values():                                                            # keep exactly the 4x set: every family paints 320 spots per cell, not all ~730 (time, disk)
        C['items'] = sorted((q for j, b in enumerate(px.BINS) for q in sorted((q for q in C['items'] if q['strength'] == b), key=lambda q: crc(f"items|{q['name']}"))[:P['quota4'][j]]), key=lambda q: q['name']); assert len(C['items']) == P['N4']
    json.dump(P, open(f'{d}/PLAN.json', 'w')); px.load_plan(d); print('largest amount: faint / mid / strong', P['quota4'], '=', P['N4'], '| PLAN', px.md5f(f'{d}/PLAN.json'))
def plant_one(gen, D, P, hc, q, bk, i, cfg):
    """gen.plant itself, one component at the planned spot, on the 17 public layers (surf_dst 13.5 - 6 = 7.5 maps layer j to bank layer j + 6: the same voxels as the 28-layer call)"""
    st = q['strength']; b = gen.Bank.__new__(gen.Bank); b.dir = bk.dir; b.index_md5 = bk.index_md5; b.items = [bk.items[i]]; b.by = {s: [0] if s == st else [] for s in gen.SI}
    if hc.get('n') != q['host']: hc.clear(); hc.update(n=q['host'], bg=np.array(D.V(q['host'])), al=D.A(q['host']))
    keep = gen.positions; gen.positions = lambda *a, **kw: iter([(q['hy0'] - 1, q['hx0'] - 1)])          # gen.warp pads its box by 1 px on each side: -1 puts the component on the planned px
    try: o, tr, un, mk = gen.plant(hc['bg'], hc['al'], b, dict(cfg, strength_mix={st: 1.0}), np.random.default_rng(crc(f"plant|{q['name']}|{q['host']}")), None, n=1)
    finally: gen.positions = keep
    assert len(un) == 1 and un[0]['y0'] == q['hy0'] - 1 and un[0]['x0'] == q['hx0'] - 1 and un[0]['src'] == q['name']; return o, tr, mk[0]
def tp_cfg(kind): gen = px.imp('fz', px.GENP, px.GENM); cfg = json.load(open(px.CFG['V06' if kind == 'INK' else 'TWIN'])); return gen, dict(gen.public_variant(cfg), surf_dst=cfg['surf_src'] - 6), gen.Bank(cfg['bank'])
def transplant(kind, d, cells, limit, out):
    px.guards(); P = px.load_plan(d); D = px.Data(); gen, cfg, bk = tp_cfg(kind); ix = {q['name']: i for i, q in enumerate(bk.items)}; arm = dict(NULL='NULL_tp', INK='SYN_tp', EVAL='EVAL_tp')[kind]
    for c in cells or P['cells']:
        Q = P['cells'][c]['eval' if kind == 'EVAL' else 'items']; o_ = sorted(range(len(Q)), key=lambda i: (Q[i]['host'], i))[:limit]; V, L, B, hc, t0 = {}, {}, {}, {}, time.time()
        for i in o_:
            q = Q[i]; o, _, _ = plant_one(gen, D, P, hc, q, bk, ix[q['name']], cfg); y, x = q['hy0'] + q['oy'], q['hx0'] + q['ox']; V[i] = o[:, y:y + px.CR, x:x + px.CR].copy(); L[i] = px.plan_label(D, P, q); B[i] = px.host_crop(D, q)[0]; px.guard()
        save(arm, c, P, [Q[i] for i in sorted(V)], np.stack([V[i] for i in sorted(V)]), np.stack([L[i] for i in sorted(V)]), out, dict(generator='code/frozen/gen_9a29850a.py', gen_md5=px.GENM, config_md5=px.md5f(px.CFG['V06' if kind == 'INK' else 'TWIN']), gen_train_segs=[]), [B[i] for i in sorted(V)]); print(f'  {(time.time() - t0) / len(V):.2f} s/crop', flush=True)
def change(V, B, L):
    """per crop, inside the ink mask: share of voxels that differ from the untouched background, and their mean absolute change in grey levels"""
    o = []
    for v, b, l in zip(V, B, L): m = l == 1; d = np.abs(v[:, m].astype(int) - b[:, m]); o.append(((d > 0).mean(), d.mean()))
    return np.array(o)
MINCH = .10
def save(arm, cell, P, Q, V, L, out, meta, B=None):
    if B is None: assert not arm.startswith(('NULL', 'EVAL')), 'REFUSED: a null set needs its backgrounds (plan items or --yx), to prove that it changes them'; ch = None
    else:
        ch = change(V, B, L); bad = [i for i in range(len(V)) if ch[i, 0] < MINCH]; assert not bad, f'REFUSED: {len(bad)} {arm} crops equal their background in the mask (under {MINCH:.0%} of voxels changed): untouched blank labelled as ink is not a null'
        meta = dict(meta, changed_share_median=float(np.median(ch[:, 0])), change_grey_median=float(np.median(ch[:, 1])))
    out = out or f"{P['dir']}/cs"; os.makedirs(out, exist_ok=True); p = f'{out}/{arm}_{cell}'; np.save(f'{p}_vol.npy', V); np.save(f'{p}_lab.npy', L)
    M = dict(arm=arm, cell=cell, plan_md5=P['md5'], names=[q.get('name') for q in Q], wins=[q['host'] for q in Q], bins=[q['strength'] for q in Q], yx=[[int(t) for t in (q['yx'] if 'yx' in q else px.spot(q))] if 'hy0' in q or q.get('yx') else None for q in Q], vol_md5=px.md5f(f'{p}_vol.npy'), lab_md5=px.md5f(f'{p}_lab.npy'), **meta); json.dump(M, open(f'{p}.json', 'w')); print(arm, cell, V.shape, 'vol', M['vol_md5'], f'footprint {px.guard():.1f} GB', flush=True)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True); x = s.add_parser('split-cgen'); x.add_argument('out'); x = s.add_parser('split-lists'); x.add_argument('out'); [x.add_argument(f'--{k}', default='') for k in ('name', 'gen', 'plant', 'test', 'forbid')]; x = s.add_parser('plan'); x.add_argument('split')
    x = s.add_parser('transplant'); x.add_argument('kind', choices=['NULL', 'INK', 'EVAL']); x.add_argument('dir'); x.add_argument('--cells'); x.add_argument('--limit', type=int); x.add_argument('--out'); a = a.parse_args(); os.makedirs(px.OUT, exist_ok=True); sl = lambda t: [q for q in t.split(',') if q]
    if a.cmd == 'split-cgen': split_cgen(a.out)
    elif a.cmd == 'split-lists': sp = dict(name=a.name, cells={'c0': dict(gen_segs=sl(a.gen), plant_segs=sl(a.plant), test_segs=sl(a.test))}, forbidden_segs=sl(a.forbid)); assert a.name; sp['small_overlaps'] = px.check_split(sp); json.dump(sp, open(a.out, 'w'), indent=1); print(a.out)
    elif a.cmd == 'plan': plan(a.split)
    else: transplant(a.kind, a.dir, a.cells and a.cells.split(','), a.limit, a.out)
