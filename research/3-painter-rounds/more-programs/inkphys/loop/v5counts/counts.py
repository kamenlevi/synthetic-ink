""""""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from crops_loop import *
half = sys.argv[1]; T = table(); side = SIDE[half]; R = np.load(f'{HERE}/crops/REAL_{half}_LOOP.npz'); z = np.load(f'{HERE}/r1/F_REAL_{half}.npz'); out = dict(half=half)
o, K = z['other'], z['K']; n = len(o); near = np.zeros(n); cov = o.mean((1, 2))
for i in range(n): d = cv2.distanceTransform((~K[i]).astype(np.uint8), cv2.DIST_L2, 5); near[i] = o[i][(d > 0) & (d <= 20)].mean()
h = o.any((1, 2)); out['a'] = dict(letters=n, with_neighbour_ink=int(h.sum()), share=round(float(h.mean()), 3), median_cover_all=round(float(np.median(cov)), 4), median_cover_of_those=round(float(np.median(cov[h])), 4), within_20px=round(float((near > 0).mean()), 3), over_1pct_of_crop=round(float((cov > .01).mean()), 3))
D = json.load(open(f'{LB}/diverse_v3/v5/dials/DIALS_{side}_v4ro1.json'))['dials']['SP']; e = np.array(D['edges']); P = Pack(); L = []; small = 0
for w in sorted(x for x, r in T.items() if r[0] == half and r[2] == 'LOOP'):
    v, t, pap = P.win(w); ink = t >= 128; lab, m = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (v == 0).mean(0)
    H, W = lab.shape; A = np.bincount(lab[pap].ravel(), minlength=m + 1)
    for c, sl in enumerate(ndi.find_objects(lab), 1):          # letters under 100 px are never admitted; they are only counted
        if A[c] < 1 or np.median(t[sl][lab[sl] == c]) >= 208: continue
        if A[c] < 100: small += 1; continue
        k = (lab[sl] == c) & pap[sl]; a = int(own(k).sum())
        ys, xs = np.nonzero(k); ys = ys + sl[0].start; xs = xs + sl[1].start; vm = vz[sl][k].mean(); big = np.ptp(ys) > 88 or np.ptp(xs) > 88; edge = ys.min() < C or xs.min() < C or ys.max() >= H - C or xs.max() >= W - C; L.append((np.log(a), not (big or edge or vm >= .01), big, edge))
L = np.array(L); cl = np.digitize(L[:, 0], e) - 1; ok = (cl >= 0) & (cl < 12); adm = L[:, 1] > 0; assert adm.sum() == n, (adm.sum(), n)
out['b'] = dict(edges_px=np.round(np.exp(e)).astype(int).tolist(), dial_n=D['n'], faint_letters=len(L), outside_classes=int((~ok).sum()), before=np.bincount(cl[ok], minlength=12).tolist(), after=np.bincount(cl[ok & adm], minlength=12).tolist(), after_outside=int((adm & ~ok).sum()), refused_size=int((~adm & (L[:, 2] > 0)).sum()), refused_edge_only=int((~adm & (L[:, 3] > 0) & (L[:, 2] == 0)).sum()), under_100px=small)
f = f'{HERE}/v5counts/COUNTS_{half}.json'; json.dump(out, open(f, 'w'), indent=1); print(json.dumps(out)); print(f, md5f(f))
import resource; print("RSS GB %.2f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30))
