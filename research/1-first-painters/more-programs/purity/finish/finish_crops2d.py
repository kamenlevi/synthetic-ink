"""lab finish 2D adapter (dry-test tool): INK AWAY FROM PLACE scores of 2D readers built by px.build_net (A3 'HS', gate4 'S') on lab halo's letters with lab place's spots,
written as FINISH_IN.npz for finish_score.py. Report-only; training halves only; CPU.
CROPS, exactly lab place's INK FLOOR (place_faces.py 3518e6f8): letter K from items3.outline, K + m (m = 8 px, distance transform); donor and target = maskx's first two
'any' spots of the letter's own window (then 'near'); letters with fewer than two spots are left out.
  paste = target crop with K + m taken from the real letter (tgtink)        seam = target crop with K + m taken from the donor's bare papyrus (tgtfill)
SCORES, GLASS33's (glass33.py 10134789): the crop pasted into its window inside glass33.box (>= 64 px of context, 8-px grid), px.infer, px.smooth, the crop's K px ranked
among the window's blank px (px.allow_of) of the UNMODIFIED window's smoothed map, mean over K.
G0 (lab place's untrained difference of Gaussians, its own 40-px pad) is computed alongside: it must reproduce lab place's IF[:, G0] exactly, else the crops are not lab place's.

  SPEC = NET:random:seed,seed  (untrained, torch seed)  |  NET:file:/abs/A3__R__1B__s1.pt,/abs/...  (NET = HS or S); key = '<cell>:<seed>'   (env LE_DIALS)"""
import argparse, hashlib, json, os, re, sys, time
import cv2, numpy as np
HALO, PLACE, INKR = 'LABS/LAB_HALO_0211', 'LABS/LAB_HALO_0211/place', 'DISK/prizes_renders/the painter lab/a3main'
PACK, SPLIT = 'LABS/first_painters/data/cgen5/pack', 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'
PIN = {f'{PLACE}/code/place_faces.py': '3518e6f8887fb9fd6af02cbdf2e93751', f'{HALO}/code/halo_ctrl.py': 'b3229882388bde867f833879d76b27a3',
       'LABS/first_painters/code/proxy4/next/glass33.py': '101347895d501aec0551da5d2392b537'}
SWAP4 = 'LABS/first_painters/data/teach/SWAP4_SET.md5'; MPX, PAD = 8, 40
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def readers(spec, cell, px, a2, torch):
    net_, kind, rest = spec.split(':', 2); assert net_ in ('HS', 'S') and kind in ('random', 'file'); o = []
    pins = dict(l.split()[::-1] for l in open(SWAP4) if l.strip()) if os.path.exists(SWAP4) else {}
    for x in rest.split(','):
        if kind == 'random':
            torch.manual_seed(int(x)); m = px.build_net(a2.NETS[net_]); o.append((f'{cell}:{int(x)}', m.eval(), dict(net=net_, init='random', seed=int(x))))
        else:
            b = os.path.basename(x); mm = re.match(r'^(A3|G4)__(\w+?)__(\w\w)__s(\d+)\.pt$', b); assert mm and mm.group(3) == cell, f'REFUSED: {b} is not a reader of cell {cell}'
            h = md5f(x); assert b not in pins or pins[b] == h, f'REFUSED: {b} md5 differs from SWAP4_SET.md5'
            m = px.build_net(a2.NETS[net_]); m.load_state_dict(torch.load(x, map_location='cpu', weights_only=True)); o.append((f'{cell}:{int(mm.group(4))}', m.eval(), dict(net=net_, file=x, md5=h, arm=mm.group(2), pinned=b in pins)))
    return o
def main(a):
    for p, h in PIN.items(): assert md5f(p) == h, f'REFUSED: {p} changed'
    t00 = time.time(); sys.path.insert(0, f'{HALO}/code'); import halo_ctrl as HC; sys.path[:0] = [HC.FN, HC.F4]; import a3data as A, items3, diag_ct as DC, glass33 as G, stem3, torch
    cv2.setNumThreads(2); torch.set_num_threads(2); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision(); c = a.cell; f = int(c[0])
    Z = dict(np.load(f'{HALO}/runs/halo_{c}.npz')); Q = dict(np.load(f'{HALO}/runs/maskx_{c}.npz')); PL = dict(np.load(f'{PLACE}/runs/place_{c}.npz')); assert (Z['item'] == Q['item']).all() and (PL['letter_item'] == Z['item']).all()
    d = f'{INKR}/ink_{c}'; J = json.load(open(f'{d}/INK.json')); assert not J['dry'] and J['split_md5'] == A.md5f(SPLIT), 'REFUSED: not the set lab place used'
    w = DC.lean(np.load(f"{os.environ['LE_DIALS']}/unit.npy"))[0]; D = A.Data(PACK, f); P = items3.cg5.Pack(PACK, f, 'train'); assert P.names == D.names; I = np.load(f'{d}/ITEMS3_{c}.npz')['items']
    sel = np.flatnonzero((Z['scroll'].astype(str) == a.scroll) & (PL['spot_kind'].astype(str) != 'none'))
    if a.limit: sel = sel[:a.limit]
    RP_, RR_ = readers(a.P, c, px, a2, torch), readers(a.R, c, px, a2, torch); RD = RP_ + RR_; n = len(sel)
    S = {k: np.full((len(RD), n), np.nan) for k in ('paste', 'seam')}; G0 = np.full((n, 2), np.nan); sm = px.smooth; img = lambda V, st: np.tensordot(w, (np.asarray(V, np.float32) - st[0]) / st[1], 1)
    g0 = lambda x: cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), 6.0); tw = np.zeros(len(RD)); boxchk = []; hc = hashlib.md5()
    print(f'{c}: {n} {a.scroll} letters with two spots, {len(set(Z["win"][sel].astype(str)))} windows, readers P {[k for k, _, _ in RP_]} R {[k for k, _, _ in RR_]}; set-up {time.time() - t00:.0f} s', flush=True)
    for nm in sorted(set(Z['win'][sel].astype(str))):
        t1 = time.time(); V = D.V(nm); T = np.asarray(D.T(nm)); pp = np.asarray(D.P(nm)); st = px.norm_stats(D, [nm])[0]; Hh, Ww = T.shape; bl = px.allow_of(T, pp)
        SG = sm(g0(img(V, st))); sbG = np.sort(SG[bl]); js = [k for k, j in enumerate(sel) if str(Z['win'][j]) == nm]; C = []
        for k in js:
            j = sel[k]; r = I[int(Z['item'][j])]; y, x = int(r[4]), int(r[5]); K = items3.outline(P, r)[0]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); Km = K | (sd <= MPX)
            sp = [tuple(map(int, q)) for q in Q['pos_any'][j] if q[0] >= 0]
            if len(sp) < 2: sp = sp + [tuple(map(int, q)) for q in Q['pos_near'][j] if q[0] >= 0]
            (dy, dx), (ty, tx) = sp[0], sp[1]; own_c, don_c, tgt_c = (np.asarray(V[:, p:p + 160, q:q + 160]) for p, q in ((y, x), (dy, dx), (ty, tx)))
            tgtfill = tgt_c.copy(); tgtfill[:, Km] = don_c[:, Km]; tgtink = tgt_c.copy(); tgtink[:, Km] = own_c[:, Km]; hc.update(tgtink.tobytes() + tgtfill.tobytes() + repr((nm, ty, tx)).encode())
            def gscore(crop):
                y0, y1, x0, x1 = max(ty - PAD, 0), min(ty + 160 + PAD, Hh), max(tx - PAD, 0), min(tx + 160 + PAD, Ww); v = np.array(V[:, y0:y1, x0:x1]); s_ = (slice(ty - y0, ty - y0 + 160), slice(tx - x0, tx - x0 + 160))
                v[(slice(None),) + s_] = crop; return float(px.rank_in(sbG, sm(g0(img(v, st)))[s_][K]).mean())
            G0[k] = gscore(tgtink), gscore(tgtfill); C.append((k, K, ty, tx, tgtink, tgtfill))
        for ri, (key, net, info) in enumerate(RD):
            t2 = time.time()
            with torch.no_grad():
                full = sm(px.infer(net, V, st, 'cpu')); sb = np.sort(full[bl])
                for (k, K, ty, tx, ink, fill) in C:
                    y0, y1, x0, x1 = G.box(ty, tx); s = (slice(ty - y0, ty - y0 + 160), slice(tx - x0, tx - x0 + 160))
                    def score(crop):
                        v = np.array(V[:, y0:y1, x0:x1]); v[(slice(None),) + s] = crop; return px.smooth(px.infer(net, v, st, 'cpu'))[s]
                    if not boxchk or len(boxchk) < 3: boxchk.append(float(np.abs(score(np.asarray(V[:, ty:ty + 160, tx:tx + 160])) - full[ty:ty + 160, tx:tx + 160]).max()))
                    S['paste'][ri, k] = float(px.rank_in(sb, score(ink)[K]).mean()); S['seam'][ri, k] = float(px.rank_in(sb, score(fill)[K]).mean())
            tw[ri] += time.time() - t2
        print(f'{c}: window {nm}: {len(js)} letters, {time.time() - t1:.0f} s (total {time.time() - t00:.0f} s)', flush=True)
    lab = PL['IF'][sel, 0]; dG = float(np.nanmax(np.abs((G0[:, 0] - G0[:, 1]) - lab))); ok = bool(dG == 0.0)
    print(f'G0 EQUALITY with lab place IF[:, G0]: max |diff| {dG:.2e} -> {"EXACT" if ok else "NOT EXACT: crops differ from lab place"}; box check (crop map in its box vs whole-window map) max {max(boxchk) if boxchk else float("nan"):.2e}', flush=True)
    nP = len(RP_); seenP = np.array([[info.get('init') != 'random'] * n for _, _, info in RP_]); seenR = np.array([[info.get('init') != 'random'] * n for _, _, info in RR_])
    meta = dict(family=f"2D px.build_net ({a.P.split(':')[0]} / {a.R.split(':')[0]})", producer='finish_crops2d.py', code=md5f(os.path.abspath(__file__)), m_px=MPX, dry=True, cell=c, scroll=a.scroll,
                crops_md5=hc.hexdigest(), readers=[dict(key=k, **i) for k, _, i in RD], g0_equal=ok, g0_maxdiff=dG, box_check=max(boxchk) if boxchk else None, seconds_per_reader=dict(zip([k + ('/P' if i < nP else '/R') for i, (k, _, _) in enumerate(RD)], tw.round(1).tolist())),
                seconds_total=round(time.time() - t00, 1), letters=n, windows=len(set(Z['win'][sel].astype(str))), inputs={p: h for p, h in PIN.items()} | {'halo': md5f(f'{HALO}/runs/halo_{c}.npz'), 'maskx': md5f(f'{HALO}/runs/maskx_{c}.npz'), 'place': md5f(f'{PLACE}/runs/place_{c}.npz')}, torch=torch.__version__)
    np.savez(a.out, letter=np.array([f'{c}:{int(Z["item"][j])}' for j in sel]), place=np.array([f'{c} {Z["place"][j]}' for j in sel]), cls=np.array([int(I[int(Z['item'][j])][0]) for j in sel]), scroll=Z['scroll'][sel].astype(str),
             P_key=np.array([k for k, _, _ in RP_]), R_key=np.array([k for k, _, _ in RR_]), P_paste=S['paste'][:nP], P_seam=S['seam'][:nP], R_paste=S['paste'][nP:], R_seam=S['seam'][nP:], P_seen=seenP, R_seen=seenR,
             G0_paste=G0[:, 0], G0_seam=G0[:, 1], LABPLACE_IF_G0=lab, meta=np.array(json.dumps(meta)))
    print(f'{c}: done, {n} letters x {len(RD)} readers, {time.time() - t00:.0f} s; per reader {dict(zip([k for k, _, _ in RD], tw.round(0).tolist()))}', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cell'); p.add_argument('out'); p.add_argument('--P', required=True); p.add_argument('--R', required=True); p.add_argument('--scroll', default='PHerc0814'); p.add_argument('--limit', type=int, default=0); main(p.parse_args())
