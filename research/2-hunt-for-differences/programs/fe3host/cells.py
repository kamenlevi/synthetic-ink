"""lab fe3host (the test rulesf952b17): the TR2 (i)-type letter table of ANY SPLIT3 cell's TRAIN half, so FE3's targets can be measured cell by cell.
This is tr2.py 560c8351's letters() + select()'s surface + run1()'s l4 finiteness (the selection basics / depth use: sel = isfinite(l4)), copied, with these DISCLOSED adapters only:
  (A1) the cell is a parameter (tr2 hard-codes '0B'); 'i' = the cell's TRAIN half, 'other' = its TEST half (place_in_other_half as tr2);
  (A2) the pack fold = the cell's fold (cg5.Pack(PACK, fold, 'train')); the shares file = TINY_SHARES (fold 0, as tr2) / places/FOLD1_SHARES.json 0d3cad59 (fold 1, lab places);
  (A3) fold 1: the old H1 guard (window in 1B train -> excluded; tr2.no_h1) is NOT applied, because (237) 3 orders 1A / 1B targets from their own train halves; LIST_ea1 / V2 TEST / reserve exclusions are kept;
  (A4) 00P2 letters are KEPT and tagged (beside line, (237) 7); tr2 keeps 0139 / 0814 only. The pooled reproduction uses 0139 + 0814 exactly as tr2.
Plumbing check (cells.py check): cell 0B rebuilt here must equal TR2_LETTERS_i.npz 0c3bb45b (w, own, near, D, K, surf, place, scroll, tb) and TR2_i.npz's isfinite(l4), bitwise, on its 0139 / 0814 letters.
"""
import os, sys, json, time
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tr2 as T2
E, np, cv2, cg5 = T2.E, T2.np, T2.cv2, T2.cg5
HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'; os.makedirs(OUT, exist_ok=True)
V2IN = os.environ.get('FE3HOST_V2IN') == '1'; SUF = '_v2in' if V2IN else ''          # (P2, asked of the judge 12:3x): FE3HOST_V2IN=1 lifts ONLY the V2-TEST exclude (both folds); files get _v2in
PIN = {f'{LB}/tratio2/tr2.py': '560c8351fdc9f525d8402448fa4b5a01', f'{LB}/places/FOLD1_SHARES.json': '0d3cad59', E.SPLIT: '9a50c243ad3e181ed336c78768dbcb63', E.LIST_ea1: '7b71be78', E.V2S: '04d3afa8', E.RES: '1da6cdbc'}
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    for f, m in PIN.items(): E.md5f(f).startswith(m) or stop(f'{f} is not at its pinned md5 {m}')
def letters(px, cell):
    fold = int(cell[0]); SP = json.load(open(E.SPLIT)); SH = json.load(open(E.SHARES if fold == 0 else f'{LB}/places/FOLD1_SHARES.json')); keep = {n for n in SH['rows'] if n not in SH['dropped']}
    tw, other = sorted(set(SP['cells'][cell]['train']) & keep), set(SP['cells'][cell]['test'])
    t1b = set(SP['cells']['1B']['train']) if fold == 0 else set(); sel = set(json.load(open(E.LIST_ea1))['windows']); v2 = {w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part'] == 'TEST'} if not V2IN else set(); rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}
    comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; otp = {comp[x] for x in other if x in comp}; P = cg5.Pack(E.PACK, fold, 'train')
    L, C = [], dict(windows=0, components=0, other_scroll=0, small=0, not_faint=0, empty=0, place_in_other_half=0, no_near=0, no_d=0, used=0, excluded_windows=0)
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
    for w, n in enumerate(P.names):
        if n not in tw: continue
        seg = P.segs[w]
        if n in t1b or n in sel or seg in v2 or seg in rs: C['excluded_windows'] += 1; continue
        C['windows'] += 1; v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); vz = (v == 0).mean(0).astype(np.float32); HW = lab.shape
        bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            C['components'] += 1; K = (lab == int(P.comps[j, 1])) & pap
            if P.w[w]['sample'] not in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'): C['other_scroll'] += 1; continue          # (A4)
            if K.sum() < 100: C['small'] += 1; continue
            tb = int(np.digitize(np.median(t[lab == int(P.comps[j, 1])]), px.CUTS))
            if tb != 0: C['not_faint'] += 1; continue
            if vz[K].mean() >= .01: C['empty'] += 1; continue
            if comp[n] in otp: C['place_in_other_half'] += 1; continue
            ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); k = K[y0:ys.max() + 1, x0:xs.max() + 1]; dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            def site(dy, dx):
                a, b = y0 + dy, x0 + dx
                if a < 0 or b < 0 or a + k.shape[0] > HW[0] or b + k.shape[1] > HW[1]: return None
                s = (slice(a, a + k.shape[0]), slice(b, b + k.shape[1])); d = dk[s][k]
                if bad[s][k].any() or vz[s][k].mean() >= .01: return None
                return d.min(), (a, b)
            near, D, used = [], None, [(int(y0), int(x0))]; kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
            def apart(p, q):
                da, db = q[0] - p[0], q[1] - p[1]; h, w_ = k.shape
                if abs(da) >= h + 8 or abs(db) >= w_ + 8: return True
                o = np.zeros((h + 16 + 2 * abs(da), w_ + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w_ + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w_] = k; return not (o & z).any()
            for dy, dx in OFF:
                q = site(int(dy), int(dx))
                if q is None or q[0] < 8 or not all(apart(u, q[1]) for u in used[1:]): continue
                if q[0] <= 64 and len(near) < 3: near.append(q[1]); used.append(q[1])
                elif 64 < q[0] <= 160 and D is None: D = q[1]; used.append(q[1])
                if len(near) == 3 and D is not None: break
            if not near: C['no_near'] += 1; continue
            C['no_d'] += D is None; L.append(dict(w=w, n=n, place=comp[n], scroll=P.w[w]['sample'], j=j, k=k, own=(int(y0), int(x0)), near=near, D=D, tb=tb)); C['used'] += 1
    return P, L, C
def build(cell):
    pins(); px = E.A.frozen()[1]; t0 = time.time(); P, L, C = letters(px, cell); print(f'{cell}: selection {C}; {time.time() - t0:.0f} s', flush=True); S = []
    for l in L:          # tr2.select's surface: E.surface of the NEAR sites' mean CT profile over the outline (site_feats(...)[0] does not depend on s / iqr)
        V = P.sv[l['w']]; k = l['k']; nf = np.mean([E.site_feats(V, p, k, 8., 1.)[0] for p in l['near']], 0); S.append(float(E.surface(nf)))
    z = dict(surf=np.array(S), tb=np.array([l['tb'] for l in L]), w=np.array([l['w'] for l in L]), name=np.array([l['n'] for l in L]), place=np.array([l['place'] for l in L]), scroll=np.array([l['scroll'] for l in L]),
             own=np.array([l['own'] for l in L]).reshape(-1, 2), near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]).reshape(-1, 3, 2), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L]).reshape(-1, 2))
    K = [l['k'] for l in L]; LPm, MED, SAT, meas, drop = T2.measure(P, z, K); rr = np.rint(z['surf'].astype(float)).astype(int); l4, _ = T2.ell(T2.lrms(LPm, rr, T2.L4, True))
    f = f'{OUT}/CELL_{cell}{SUF}.npz'
    np.savez(f + '.tmp.npz', **z, l4=l4, K=np.array([np.packbits(k) for k in K], dtype=object), kshape=np.array([k.shape for k in K]), meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), cell=cell, v2in=V2IN, sel=C, drop=drop)), allow_pickle=True)
    os.replace(f + '.tmp.npz', f); ok = np.isfinite(l4)
    print(f'{cell}: {len(L)} letters, {ok.sum()} with l4 finite; by scroll (letters / places, l4 finite): ' + '; '.join(f'{s} {int((ok & (z["scroll"] == s)).sum())} / {len(set(z["place"][ok & (z["scroll"] == s)]))}' for s in sorted(set(z['scroll']))) + f'; drops {drop}; {f} {E.md5f(f)}; {time.time() - t0:.0f} s', flush=True)
def load(cell, scrolls=('PHerc0139', 'PHerc0814')):
    z = np.load(f'{OUT}/CELL_{cell}{SUF}.npz', allow_pickle=True); m = np.isin(z['scroll'], scrolls)
    K = [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool) for p, sh, mm in zip(z['K'], z['kshape'], m) if mm]
    return {k: z[k][m] for k in ('surf', 'tb', 'w', 'name', 'place', 'scroll', 'own', 'near', 'D', 'l4')}, K
def check():
    a, Ka = load('0B'); b, Kb = T2.load_letters('i', T2.LET_MD5['i']); Zi = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); res = {}
    res['n'] = (len(Ka), len(Kb))
    for k in ('surf', 'tb', 'w', 'name', 'place', 'scroll', 'own', 'near', 'D'): res[k] = bool(len(a[k]) == len(b[k]) and np.array_equal(np.asarray(a[k]), np.asarray(b[k])))
    res['K'] = bool(len(Ka) == len(Kb) and all(np.array_equal(x, y) for x, y in zip(Ka, Kb))); res['l4_finite'] = bool(np.array_equal(np.isfinite(a['l4']), np.isfinite(Zi['l4'])))
    res['l4_bitwise'] = bool(np.array_equal(a['l4'], Zi['l4'], equal_nan=True)); print('CHECK cell 0B rebuilt vs TR2_LETTERS_i 0c3bb45b / TR2_i: ' + json.dumps(res), flush=True); return all(v for k, v in res.items() if k != 'n')
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15')
    if sys.argv[1] == 'build': build(sys.argv[2])
    elif sys.argv[1] == 'check': sys.exit(0 if check() else 2)
