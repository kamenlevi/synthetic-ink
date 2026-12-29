"""
 1. ok: the pool's blank label is l[px.allow_of(t, pap)] = 0 (a2.Pool), so training's ok = px.allow_of(t, pap). Shown here equal, pixel for pixel, to bridge_ef's okmask (tx2.okring's ok
    without an own letter) on every fold-0 window TPLANT uses.
 2. Outline: each host's outline k (EF_PROPS K by q) is put on a 160 px tile at a fixed offset and handed to pk_of, as training hands it the tile outline; s_ef then runs on the window.
 3. s from train3arms4.s_ef against TPLANT's stored s: share with the same rounded layer (needed >= 95 %), max |diff|; rings under 200 px (not painted) counted.
"""
import sys, os, json, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); FA = 'LABS/first_painters/'; sys.path.insert(0, f'{FA}/code/proxy')
import bridge_ef as BE, train3arms4 as Q, px
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
Z = np.load(BE.TPI, allow_pickle=False); q, hw, at, s_st = Z['q'].astype(int), Z['hw'].astype(int), Z['at'].astype(int), Z['s'].astype(float); n = len(q)
E = np.load(BE.EFP, allow_pickle=False); ks = E['kshape']; KB = BE.obj(BE.EFP, 'K'); K = lambda i: np.unpackbits(np.asarray(KB[i], np.uint8))[:int(np.prod(ks[i]))].reshape(ks[i]).astype(bool)
import importlib.util; sp = importlib.util.spec_from_file_location('cg5', f'{FA}/code/frozen/cgen5/cg5.py'); cg5 = importlib.util.module_from_spec(sp); sp.loader.exec_module(cg5)
P = cg5.Pack(BE.PACK, 0, 'train'); OK, same_ok = {}, {}
for w in sorted(set(hw.tolist())):
    t, pap = np.asarray(P.t[w]), np.asarray(P.pap[w]); OK[w] = px.allow_of(t, pap); same_ok[w] = bool(np.array_equal(OK[w], BE.okmask(t, pap)))
s_tr, nr, notile = np.full(n, np.nan), np.zeros(n, int), 0
for i in range(n):
    k = K(int(q[i])); p = tuple(int(v) for v in at[i]); oy, ox = 12, 12
    T_ = max(160, k.shape[0] + 2 * oy, k.shape[1] + 2 * ox)      # the test tile: 160 px as in training, larger only where the outline needs it (pk_of takes any size)
    Kt = np.zeros((T_, T_), bool); Kt[oy:oy + k.shape[0], ox:ox + k.shape[1]] = k; p2, k2 = Q.pk_of(Kt, p[0] - oy, p[1] - ox)
    r = Q.s_ef(P.sv[int(hw[i])], OK[int(hw[i])], p2, k2); nr[i] = r[1]
    if r[0] is not None: s_tr[i] = r[0]
ok_ = np.isfinite(s_tr); d = s_tr[ok_] - s_st[ok_]; same = float(np.mean([round(a) == round(b) for a, b in zip(s_tr[ok_], s_st[ok_])])) if ok_.any() else 0.
print(f'OK MASK: pool label 0 (px.allow_of) == bridge_ef.okmask on {sum(same_ok.values())} / {len(same_ok)} fold-0 windows')
print(f'train3arms4.s_ef (md5 {md5f(Q.__file__)}) via pk_of on {n} TPLANT hosts: painted {int(ok_.sum())}, ring < 200 px (not painted) {int((~ok_).sum()) - notile}, outline too large for the test tile {notile}; '
      f'same rounded layer as the stored s on {same:.1%} of painted hosts (needed >= 95 %); max |diff| {np.abs(d).max() if len(d) else float("nan"):.2e}; ring px min {nr[ok_].min() if ok_.any() else 0}')
passed = all(same_ok.values()) and same >= .95 and notile == 0; print('->', 'PASS' if passed else 'FAIL')
json.dump(dict(code=md5f(os.path.abspath(__file__)), train3arms4=md5f(Q.__file__), bridge_ef=md5f(BE.__file__), tp_items=BE.TPI_MD5, ok_equal=f'{sum(same_ok.values())}/{len(same_ok)}', n=n, painted=int(ok_.sum()), same=same,
               maxdiff=float(np.abs(d).max()) if len(d) else None, passed=bool(passed)), open(sys.argv[1], 'w'), indent=1)
