"""Payoff proxy, training + evaluation. Prints no score; analyze.py reads the records.
  --reader A|B|C (default A; the ladder and its order: RECIPE.md). For B and C the untouched argus3 is scored as arm STEP0.
  run.py stage1 DIR --reader R --filed ID                       REAL + NULL_tp at the largest amount only, all cells, seeds 1,2,3 -> DIR/runs/ladder_R (24 runs)
  run.py pilot DIR --reader R --filed ID                        only after analyze.py stage1 found a passing bin: REAL, amounts 40..320, first two cells, seeds 91, 92 -> DIR/runs/pilot_R
  run.py batch DIR ladder --reader R --arms REAL,NULL_tp --s1 S --filed ID       the remaining amounts (finished runs are skipped); S must be the pilot's
  run.py batch DIR NAME --arms REAL,SYN_x,NULL_x --s1 80 --filed ID      all cells x (1x, 2x, 4x) x seeds 1,2,3 -> DIR/runs/NAME. Refused without REAL and, for every SYN_x, NULL_x on the same spots.
  run.py smoke DIR [--arms ..] [--cs D] [--steps 10]            mechanics only: 2 test windows, nothing written
GPU: --device mps --go <gpuq grant file>. Old transplant ink (SYN_tp): needs --ext2-tp "<test rules>"."""
import os, sys, json, argparse, pickle, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px, readers
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); BLOB = 150; AM = (1, 2, 4)
def code_md5s(): return {n: px.md5f(f'{HERE}/{n}') for n in ('RECIPE.md', 'px.py', 'build.py', 'ingest.py', 'readers.py', 'run.py', 'analyze.py')}
def unpack(t): return np.unpackbits(t['blank'])[:px.HW ** 2].astype(bool)
def evaluate(rd, cell, P, D, TU, evals, limit=None):
    q = P['split']['cells'][cell]; te = sorted({px.GROUP[s] for s in q['test_segs']}); W = [n for n in D.names if D.seg[n] in set(q['test_segs']) and TU[n] is not None][:limit]; g_of = {n: te.index(px.GROUP[D.seg[n]]) for n in W}; A, SB = {}, {}; t0 = time.time()
    u = {k: [] for k in ('win', 'g', 'tmed', 'auc', 'r05', 'rx', 'auc0', 'r0')}; w = {k: [] for k in ('g', 'nb', 'fx', 'blob')}
    for n in W: A[n] = px.smooth(rd.window(n)); assert np.isfinite(A[n]).all(); SB[n] = np.sort(A[n].ravel()[unpack(TU[n])])
    sec = (time.time() - t0) / len(W); Q = {n: np.quantile(SB[n], np.linspace(0, 1, 2001)) for n in W}
    for j, n in enumerate(W):
        oth = [k for k in W if g_of[k] != g_of[n]] or [k for k in W if k != n]; tx = float(np.quantile(np.concatenate([Q[k] for k in oth]), .95))      # threshold from the blank of windows of OTHER groups, every window counting the same
        t = TU[n]; tau = float(np.percentile(SB[n], 95)); lab, m = ndi.label((A[n] > tx) & unpack(t).reshape(px.HW, px.HW)); big = int((np.bincount(lab.ravel())[1:] >= BLOB).sum()) if m else 0
        ch = []                                                                     # measured chance: this window's letters and blank px read on the maps of two windows of other groups
        for k in (np.random.default_rng([j, 31]).permutation(oth)[:2] if len(W) > 2 else oth[:1]): s0 = np.sort(A[k].ravel()[unpack(t)]); ch.append((px.unit_auc(A[k], t, s0), px.rec_at(A[k], t, float(np.percentile(s0, 95)))))
        u['auc0'].append(np.mean([x for x, _ in ch], 0)); u['r0'].append(np.mean([x for _, x in ch], 0))
        for k, v in (('win', np.full(t['n'], j)), ('g', np.full(t['n'], g_of[n])), ('tmed', t['tmed']), ('auc', px.unit_auc(A[n], t, SB[n])), ('r05', px.rec_at(A[n], t, tau)), ('rx', px.rec_at(A[n], t, tx))): u[k].append(v)
        for k, v in (('g', g_of[n]), ('nb', len(SB[n])), ('fx', float((SB[n] > tx).mean())), ('blob', big / (len(SB[n]) / 1e6))): w[k].append(v)
    R = {f'u_{k}': np.concatenate(v) for k, v in u.items()} | {f'w_{k}': np.array(v) for k, v in w.items()} | dict(groups=np.array(te), wins=np.array(W))
    for fam, (V, L, wins, bins) in evals.items():                                  # a family's null planted on held-out windows: rank of the map on the footprint among that window's blank px, after and before planting
        e = {k: [] for k in ('g', 's', 'after', 'before')}; at = {x['host'] + x['name']: x for x in P['cells'][cell]['eval']}; nm = evals_names[fam, cell]
        for v, l, n, b, name in zip(V, L, wins, bins, nm):
            if n not in SB: continue
            it = at[n + name]; h, _ = px.host_crop(D, it); m = l == 1; a, c = (float(px.rank_in(SB[n], px.smooth(rd.patch(n, x, *px.spot(it)))[m]).mean()) for x in (v, h))
            for k, x in (('g', g_of[n]), ('s', px.BINS.index(b)), ('after', a), ('before', c)): e[k].append(x)
        R |= {f'e_{fam}_{k}': np.array(v) for k, v in e.items()}
    return R, A, sec
evals_names = {}
def load_eval(P, D, cell, fam):
    d = f"{P['dir']}/cs/EVAL_{fam}_{cell}"; M = json.load(open(f'{d}.json')); assert M['plan_md5'] == P['md5'] and {D.seg[w] for w in M['wins']} <= set(P['split']['cells'][cell]['test_segs']) and md(d, M); evals_names[fam, cell] = M['names']; return np.load(f'{d}_vol.npy', mmap_mode='r'), np.load(f'{d}_lab.npy'), M['wins'], M['bins']
def md(d, M): return px.md5f(f'{d}_vol.npy') == M['vol_md5'] and px.md5f(f'{d}_lab.npy') == M['lab_md5']
def pairs(P, arms, cells):
    """SYN_x and NULL_x: same spots, same labels, same order"""
    for a in arms:
        if a.startswith('SYN_'):
            s = 'NULL_' + a[4:]; assert s in arms, f'REFUSED: {a} without {s}'
            for c in cells: x, y = (json.load(open(f"{P['dir']}/cs/{k}_{c}.json")) for k in (a, s)); assert all(x[k] == y[k] for k in ('names', 'wins', 'bins', 'lab_md5')), f'{a} and {s} differ in spots, labels or order'
def record(rd, P, D, TU, evals, arm, cell, amount, seed, out, meta, tt, limit=None):
    t = time.time(); R, A, sec = evaluate(rd, cell, P, D, TU, evals, limit); tm = dict(train=tt, eval=time.time() - t, forward_per_window=sec)
    if out: p = f'{out}/{arm}__{cell}__n{amount}__s{seed}.npz'; np.savez_compressed(p + '.tmp.npz', meta=json.dumps(dict(meta, arm=arm, cell=cell, amount=amount, seed=seed, sec=tm)), **R); os.replace(p + '.tmp.npz', p)
    print(f'{arm} {cell} n{amount} s{seed}: train {tt:.0f} s, eval {tm["eval"]:.0f} s, footprint {px.guard():.1f} GB', flush=True); return R, A, tm
def cell_runs(rd, P, D, TU, S, neg, evals, todo, cell, out, meta, steps=None, limit=None, ids=None):
    """todo = [(arm, amount, seed)]; reader C fits up to 6 layers, then reads the windows once"""
    last = None
    for i in range(0, len(todo), rd.chunk):
        part = todo[i:i + rd.chunk]; tt = []
        if rd.chunk > 1: rd.reset()
        for j, (arm, n, s) in enumerate(part):
            t = time.time(); rd.fit(S[arm], neg, px.subset(S[arm]['b'], n, P['quota4'], s) if ids is None else ids, 1000 * s + zlib.crc32(cell.encode()) % 997, steps); tt.append(time.time() - t)
            if rd.chunk == 1: last = record(rd, P, D, TU, evals, arm, cell, n, s, out, meta, tt[0], limit)
        if rd.chunk > 1:
            for j, (arm, n, s) in enumerate(part): last = record(rd.view(j), P, D, TU, evals, arm, cell, n, s, out, meta, tt[j], limit)
    return last
def main():
    p = argparse.ArgumentParser(); p.add_argument('--reader', default='A', choices=list('ABC')); p.add_argument('cmd', choices=['stage1', 'pilot', 'batch', 'smoke']); p.add_argument('dir'); p.add_argument('name', nargs='?'); p.add_argument('--arms', default='REAL'); p.add_argument('--s1', type=int); p.add_argument('--cells'); p.add_argument('--seeds', default='1,2,3'); p.add_argument('--filed'); p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--ext2-tp', dest='tp'); p.add_argument('--steps', type=int, default=10); a = p.parse_args()
    import torch
    torch.set_num_threads(4); px.guards(); P = px.load_plan(a.dir); D = px.Data(); arms = a.arms.split(','); cells = a.cells.split(',') if a.cells else list(P['cells'])
    assert a.device == 'cpu' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; assert 'SYN_tp' not in arms or a.tp, 'REFUSED: the old transplant ink failed the safety gate; training on it needs an the checker test rules'
    if a.cmd == 'smoke': amounts, seeds, out, cells = (40,), (1,), None, cells[:1]
    else:
        assert a.filed, 'REFUSED: file RECIPE.md with the checker first (--filed ID)'
        J = lambda n: json.load(open(f'{a.dir}/runs/{n}_{a.reader}.json')) if os.path.exists(f'{a.dir}/runs/{n}_{a.reader}.json') else {}
        assert a.cells is None, 'all cells, or the pilot\'s fixed two'
        if a.cmd == 'stage1': arms, amounts, seeds, name = ['REAL', 'NULL_tp'], (P['N4'],), (1, 2, 3), 'ladder'
        elif a.cmd == 'pilot': assert J('STAGE1').get('pass'), 'REFUSED: no bin of this reader has passed stage 1'; arms, amounts, seeds, cells, name = ['REAL'], (40, 80, 160, 320), (91, 92), cells[:2], 'pilot'
        else: assert a.name and a.s1 and 4 * a.s1 <= P['N4'] and 'REAL' in arms and len(arms) > 1 and a.cells is None, 'a batch = all cells, REAL and a NULL'; assert J('PILOT').get('s1') == a.s1, 'REFUSED: 1x must be the one this reader\'s pilot set'; amounts, seeds, name = [k * a.s1 for k in AM], [int(x) for x in a.seeds.split(',')], a.name; assert len(seeds) >= 3
        pairs(P, arms, cells); out = f'{a.dir}/runs/{name}_{a.reader}'; os.makedirs(out, exist_ok=True)
    TU = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); meta = dict(reader=a.reader, device=a.device, filed=a.filed, tp=a.tp, code=code_md5s(), plan=P['md5']) if out else {}; fams = sorted({x.split('_', 1)[1] for x in arms if '_' in x})
    rd = readers.LADDER[a.reader](D, a.device)
    for c in cells:
        neg = px.load_set('NEG', c, P, D); neg = px.take(neg, list(range(P['N4'] if a.cmd != 'smoke' else 8))); ev = {f: load_eval(P, D, c, f) for f in fams if os.path.exists(f"{a.dir}/cs/EVAL_{f}_{c}.json")}; assert a.cmd == 'smoke' or len(ev) == len(fams), 'a family without its EVAL set'
        have = lambda arm, n, s: out and os.path.exists(f'{out}/{arm}__{c}__n{n}__s{s}.npz')
        if a.reader != 'A' and not have('STEP0', 0, 0): z = readers.ReaderB(D, a.device).fit(None, None, None, 0, 0); record(z, P, D, TU, ev, 'STEP0', c, 0, 0, out, meta, 0, 2 if a.cmd == 'smoke' else None)
        todo = [(arm, n, s) for arm in arms for n in amounts for s in seeds if not have(arm, n, s)]; S = {arm: px.load_set(arm, c, P, D) for arm in {t[0] for t in todo}}; assert a.reader == 'A' or all(None not in z['yx'] for z in S.values()), 'readers B and C need crop positions (plan items or --yx)'
        if hasattr(rd, 'F'): rd.F.clear()
        cell_runs(rd, P, D, TU, S, neg, ev, todo, c, out, meta, a.steps if a.cmd == 'smoke' else None, 2 if a.cmd == 'smoke' else None)
if __name__ == '__main__': main()
