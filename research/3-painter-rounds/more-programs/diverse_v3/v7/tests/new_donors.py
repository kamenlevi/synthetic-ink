"""new_donors.py: donor letters the painter does not use yet, from labelled TRAIN windows of public scrolls already on disk (the painter lab's cgen5 pack: 0139 / 0814 / 0500P2). Labels only: no CT voxel, no Paris 4, no 0211.
WINDOWS (listed by name in the output): (1) fold 1, part 'train' (SPLIT3 cells 1A + 1B); (2) the 0500P2 windows of cell 0B's own TRAIN half (their letters were left out of the ink stock). NOT opened: windows of which more than 1 % lies on a segment that also carries reserved windows (SPLIT3 reserve_segment_share); cell 0B's TEST half (= 0A), every 'inner' window of both folds, all windows SPLIT3 leaves out.
Letter rule = cg5.Pack / items3.masks / main4.Ink, line for line, except that the 160 px tile is centred on the letter and a letter gives ONE outline: pieces of closing(t >= 128, 3) & ink, >= 100 px; halo M = dil(own t >= 64 footprint, R_APPLY); stored ink = t >= 128 inside M (so neighbours stay, as in the old stock); papyrus / strip conditions as Pack.pos.
"""
import sys, os, json, hashlib; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H + '/../v6'); import numpy as np, cv2; from scipy import ndimage as ndi; import dv
F = 'LABS/first_painters/'; G = f'{F}/data/proxy4/grounds/full255'; S = 160; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); CFG = json.load(open(f'{F}/code/cgen4/CFG5.json')); R, MM = CFG['r_apply'], CFG['hidden_max']
out = sys.argv[1]; os.path.exists(out) and sys.exit('exists'); W = {q['win']: q for q in json.load(open(f'{G}/pack/MANIFEST_V5.json'))['windows']}; ST = json.load(open(f'{G}/pack/STORES.json'))['stores']; C = json.load(open(f'{G}/SPLIT3.json'))['cells']
L = sorted(C['1A']['train'] + C['1B']['train']) + sorted(w for w in C['0B']['train'] if W[w]['sample'] == 'PHerc0500P2'); RS = json.load(open(f'{G}/SPLIT3.json'))['reserve_segment_share']; DROP = [w for w in L if RS.get(w, 0) > .01]; L = [w for w in L if w not in set(DROP)]; print('left out, share of a segment with reserved windows > 1 %:', len(DROP), DROP); assert len(set(L)) == len(L) and not set(L) & set(C['0B']['test']) and all(W[w]['part'] == 'train' and W[w]['sample'] in ('PHerc0139', 'PHerc0814', 'PHerc0500P2') for w in L)
dil = lambda m, r: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
T = {g: np.load(f'{G}/pack/t_{g}.npy', mmap_mode='r') for g in '01'}; PP = {g: np.load(f'{G}/pack/pap_{g}.npy', mmap_mode='r') for g in '01'}; lab, M_, meta = [], [], []; n = dict(pieces=0, too_big=0, papyrus=0)
for wi, w in enumerate(L):
    g, i = ST[w]; t = np.asarray(T[g][i]); strip = np.zeros(t.shape, bool)
    for s in W[w]['mask']: strip[slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
    pap = np.unpackbits(np.asarray(PP[g][i]), axis=-1).astype(bool) & ~strip; ink = t >= 128; l, k = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); dist, (iy, ix) = ndi.distance_transform_edt(l == 0, return_indices=True); hal = np.where((t >= 64) & (dist <= 12), l[iy, ix], 0)
    for c, sl in enumerate(ndi.find_objects(l), 1):
        K0 = l[sl] == c; a = int(K0.sum())
        if a < 100: continue
        n['pieces'] += 1; ya, yb, xa, xb = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if max(yb - ya, xb - xa) > S - 2 * dv.MARGIN: n['too_big'] += 1; continue
        y0, x0 = (int(np.clip((p + q) // 2 - S // 2, 0, t.shape[0] - S)) for p, q in ((ya, yb), (xa, xb))); q = (slice(y0, y0 + S), slice(x0, x0 + S)); K = l[q] == c; M = dil((hal[q] == c) | K, R); pp = pap[q]
        if K.sum() != a or M.mean() > MM or pp[M].mean() < .98 or (strip[q] & M).any() or (pp & ~M).sum() < 4000: n['papyrus'] += 1; continue
        cut = ya == 0 or xa == 0 or yb == t.shape[0] or xb == t.shape[1]; lab.append((t[q] >= 128) & M); M_.append(np.packbits(M)); meta.append((wi, c, y0, x0, a, cut, int(np.median(t[sl][K0]))))
meta = np.array(meta); lab = np.array(lab); np.savez_compressed(out, lab=lab, M=np.array(M_), meta=meta, cols=np.array(['win', 'piece', 'y0', 'x0', 'npx_ink', 'cut', 'tmed']), wins=np.array(L), scroll=np.array([W[w]['sample'] for w in L]), group=np.array(['fold1' if W[w]['fold'] == 1 else '0B_00P2' for w in L]), src=np.array([md5f(f'{G}/SPLIT3.json'), md5f(f'{G}/pack/MANIFEST_V5.json')]))
print(len(L), 'windows;', n, 'stored', len(lab), out, md5f(out))
