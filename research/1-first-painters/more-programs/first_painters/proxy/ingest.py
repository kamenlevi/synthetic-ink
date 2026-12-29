"""Payoff proxy, entry for any generator family (cgen, TUNERS, ...). Writes crop sets cs/<ARM>_<cell>. ARM = SYN_<family>, NULL_<family> (its ACTIVE control: a non-ink change of the same size and shape; crops equal to their background in the mask are refused) or EVAL_<family>
(its null on TEST windows). Two input forms:
  ingest.py arrays DIR ARM --vol V.npy --masks M.npy --wins W.json [--names N.json | --yx YX.npy] [--bins B.json] [--cell C] [--gen-segs a,b | @file.json]
      V (N, 28 or 17, H, W) uint8, H, W >= 160, 28 layers are sliced 6:23 here; M (N, H, W) bool ink mask; W window ids. --names: the crops are PLAN items, in any order (labels from the plan; the
      matched design, preferred). Else the crop is cut to 160 around the mask; --yx = top-left corner in the window (then real ink near the spot is set to ignore, and NULL / EVAL sets need it; without it everything >= 8 px off the mask counts as blank).
  ingest.py func DIR ARM --func FILE.py:NAME [--gen-segs ..] [--layers 28|17]       NAME(blank crop (L,160,160) uint8, letter mask (160,160) bool, seed int) -> edited crop, same shape, uint8
SYN_<f> and NULL_<f> must describe the same spots (same windows, labels and order): checked again by run.py."""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px, build
import numpy as np
from scipy import ndimage as ndi
D1 = f'{px.S}/data/d1merged2'
def sl17(v): assert v.dtype == np.uint8 and v.shape[-3] in (17, 28), v.shape; return v if v.shape[-3] == 17 else v[..., 6:23, :, :]
def far(out, blk, m): ch = (out != blk).any(0); return float((ch & (ndi.distance_transform_edt(~m) > 24)).mean())       # share of changed px more than 24 px from the letter
def arrays(P, D, arm, vol, masks, wins, names=None, yx=None, bins=None, cell=None, gen=(), out=None):
    V = np.load(vol, mmap_mode='r') if isinstance(vol, str) else vol; M = np.load(masks, mmap_mode='r') if isinstance(masks, str) else masks; N = len(V); assert len(M) == len(wins) == N and V.shape[-2:] == M.shape[-2:] and min(V.shape[-2:]) >= px.CR; role = 'eval' if arm.startswith('EVAL') else 'items'; used = np.zeros(N, bool)
    for c in [cell] if cell else P['cells']:
        q = P['split']['cells'][c]; segs = set(q['test_segs' if role == 'eval' else 'plant_segs']); I = [i for i in range(N) if D.seg.get(wins[i]) in segs]; R, Vo, Lo, Bo = [], [], [], []
        if names: at = {names[i]: i for i in I}; Q = [x for x in P['cells'][c][role] if x['name'] in at]; I = [at[x['name']] for x in Q]
        for k, i in enumerate(I):
            used[i] = True; v = sl17(np.asarray(V[i])); m = np.asarray(M[i]).astype(bool); assert m.any(), i; H, W = m.shape
            if names:
                x = Q[k]; assert (H, W) == (px.CR, px.CR) and x['host'] == wins[i]; l = px.plan_label(D, P, x); assert np.array_equal(l == 1, m), f"{x['name']}: mask differs from the plan"; h, _ = px.host_crop(D, x); Bo.append(h); r = dict(x, far=far(v, h, m))
            else:
                cy, cx = (int(a.mean()) for a in np.nonzero(m)); y, xx = int(np.clip(cy - 80, 0, H - px.CR)), int(np.clip(cx - 80, 0, W - px.CR)); s = (slice(y, y + px.CR), slice(xx, xx + px.CR)); l = np.where(ndi.distance_transform_edt(~m) >= 8, 0, 255).astype(np.uint8)
                if yx is not None: a, b = map(int, yx[i]); l[~D.A(wins[i])[a:a + H, b:b + W]] = 255; Bo.append(np.array(D.V(wins[i])[:, a + y:a + y + px.CR, b + xx:b + xx + px.CR]))
                l[m] = 1; v, l = v[(slice(None),) + s], l[s]; r = dict(name=None, host=wins[i], strength=bins[i] if bins else 'any', yx=None if yx is None else [a + y, b + xx])
            R.append(r); Vo.append(v); Lo.append(l)
        if R: build.save(arm, c, P, R, np.stack(Vo), np.stack(Lo), out, dict(generator='arrays', gen_train_segs=list(gen), plan_items=bool(names), far_max=max((r.get('far', 0) for r in R))), Bo or None)
    assert used.all(), f'{(~used).sum()} crops lie in windows outside this split or are not plan items: refused'
def func(P, D, arm, spec, gen=(), layers=28, cell=None, limit=None, out=None):
    path, name = spec.rsplit(':', 1); sys.path.insert(0, os.path.dirname(os.path.abspath(path))); f = getattr(px.imp('family', path), name); role = 'eval' if arm.startswith('EVAL') else 'items'
    for c in [cell] if cell else P['cells']:
        Q = P['cells'][c][role][:limit]; V, L, fr, B = [], [], [], []
        for k, q in enumerate(Q):
            b17, _ = px.host_crop(D, q); l = px.plan_label(D, P, q); m = l == 1; y, x = q['hy0'] + q['oy'], q['hx0'] + q['ox']; b = b17 if layers == 17 else np.array(np.load(f"{D1}/{q['host']}/sv.npy", mmap_mode='r')[:, y:y + px.CR, x:x + px.CR]); assert np.array_equal(sl17(b), b17); sd = build.crc(f"func|{q['name']}")      # SYN and NULL get the same seed
            o = np.asarray(f(b.copy(), m.copy(), sd)); assert o.shape == b.shape and o.dtype == np.uint8, 'the function must return the same shape, uint8'
            if k == 0: assert np.array_equal(o, f(b.copy(), m.copy(), sd)), 'the function is not deterministic in its seed'
            V.append(sl17(o).copy()); L.append(l); fr.append(far(V[-1], b17, m)); B.append(b17)
        build.save(arm, c, P, Q, np.stack(V), np.stack(L), out, dict(generator=spec, gen_md5=px.md5f(path), gen_train_segs=list(gen), plan_items=True, far_max=max(fr)), B)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('form', choices=['arrays', 'func']); a.add_argument('dir'); a.add_argument('arm'); [a.add_argument(f'--{k}') for k in ('vol', 'masks', 'wins', 'names', 'yx', 'bins', 'cell', 'func', 'out')]; a.add_argument('--gen-segs', default=''); a.add_argument('--layers', type=int, default=28, choices=[17, 28]); a = a.parse_args()
    assert a.arm.split('_')[0] in ('SYN', 'NULL', 'EVAL') and '_' in a.arm; px.guards(); P = px.load_plan(a.dir); D = px.Data(); j = lambda p: json.load(open(p)) if p else None; g = j(a.gen_segs[1:]) if a.gen_segs[:1] == '@' else [s for s in a.gen_segs.split(',') if s]
    if a.form == 'func': func(P, D, a.arm, a.func, g, a.layers, a.cell, None, a.out)
    else: arrays(P, D, a.arm, a.vol, a.masks, j(a.wins), j(a.names), np.load(a.yx) if a.yx else None, j(a.bins), a.cell, g, a.out)
