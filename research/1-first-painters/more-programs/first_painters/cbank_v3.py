"""the painter lab component bank v3 (code/cbank_v3.py = code/cbank.py 9ff03fb3 + ONLY: each component's residual R_c = (sv - lowpass_t(sv, dil & W > 0, y0,

for the target (zero-distance replanting with single weighting reproduces the volume). Selection, mask, dil, weight, tv, other, spread, tmed,
width, strength, seg, win, y0, x0 unchanged (the D1 background B is still computed: it drives the support / selection rule).)
Original docstring: the painter lab component bank (D2 input). Same residual estimator as READERWORK8 D1 (ds/d1_measure.py: per-layer normalised convolution, sigma 12, of
teacher-blank papyrus px; blank = t <= 64, >= 8 px from t >= 64, papyrus), applied to the SAME D1 TRAIN windows, but cut per WHOLE ink component
(closing-3 components of t >= 128, as unitscore) instead of per scorer unit (component x 192-px grid cell). Why: a grid-cut unit planted alone has
an artificial straight ink edge, and the 12-px dilated crop of a unit carries truncated fragments of neighbouring ink: both are planting
artefacts a discriminator (R1) or a reader could key on, and neither is a property of ink.
Background: D1's estimator; where its sigma-12 support < .05 (thick stroke cores) blended into a sigma-36 estimate of the same blank px.
Per component c (kept if it does not touch the window's 72-px margin, its 12-px dilation is >= 98 % papyrus with background support, >= 150 ink px):
  R    float16 (28, h, w): residual over the 12-px dilation of c, multiplied by a weight W in [0, 1]:
       W = 0 on OTHER ink (t >= 64 px whose nearest t >= 128 component is not c; c's own soft halo is kept) dilated 3 px, then Gaussian-softened (sigma 1.5); W tapers linearly to 0 over the outer 4 px of the
       12-px dilation (D1: the halo residual at d = -9..-12 is at the noise floor, so the taper removes no measured ink signal).
  mask bool (h, w): c's ink px (t >= 128 & closing component); tv uint8 (h, w): the teacher value on the 12-px dilation (so a planted truth is
       the real teacher field, and the scorer's own units / medians are recomputed on it exactly as for real ink); other bool: other ink px.
  strength (median t over c, P5 cuts), width (2 x median EDT on c's ridge), seg, win, y0, x0, spread (window papyrus p99 - p1 over layers 6..21).
"""
import sys, os, glob, json, hashlib, zlib
import numpy as np, cv2
from scipy import ndimage as ndi
A8 = 'LABS/READERWORK/ds'
ROOT, OUTD = sys.argv[1], sys.argv[2]; SB = 12.0; MARGIN = 72; DIL = 12; TAPER = 4
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}
DEVSEGS = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE',
           'PLACE', 'PLACE', 'PLACE'}
SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{A8}/P5_RESULT.json'))['stratum_cuts_teacher']
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
def background(sv, ok):
    w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), SB); B = np.empty(sv.shape, np.float32)
    for l in range(sv.shape[0]): B[l] = cv2.GaussianBlur(sv[l] * ok, (0, 0), SB) / np.maximum(w, 1e-3)
    return B, w
#
def lowpass_t(vol, dl, y0, x0, sig):
    """Per-layer normalised-convolution background of the TARGET over the block (px outside the halo dl; 3-sigma context pad)."""
    L, H, W = vol.shape; h, w = dl.shape; pd = int(3 * sig); ya, xa = max(0, y0 - pd), max(0, x0 - pd); yb, xb = min(H, y0 + h + pd), min(W, x0 + w + pd)
    m = np.ones((yb - ya, xb - xa), np.float32); m[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w][dl] = 0
    den = ndi.gaussian_filter(m, sig, mode='nearest'); out = np.empty((L, h, w), np.float32)
    for l in range(L):
        num = ndi.gaussian_filter(vol[l, ya:yb, xa:xb] * m, sig, mode='nearest'); out[l] = (num / np.maximum(den, 1e-6))[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
    return out
os.makedirs(OUTD, exist_ok=True); index = []
for wd in sorted(glob.glob(f'{ROOT}/a8_*')):
    if not os.path.exists(f'{wd}/win.json'): continue
    j = json.load(open(f'{wd}/win.json')); seg = j['seg']; wn = os.path.basename(wd)
    assert j['role'] in ('D1', 'D1b') and SPL[seg] == 'TRAIN' and seg not in DEVSEGS, wd   # c2: D1b (READERWORK8 fetch, TRAIN only) accepted
    assert seg not in RES, f'REFUSED reserved segment {wd}'
    assert not any(x in wn or x in j.get('sample', '') or x in os.path.realpath(wd).replace('_WORK', '') for x in ('0841', '0211', 'TEST', 'LIST_9f7')), wd   #
    sv = np.load(f'{wd}/sv.npy').astype(np.float32); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool)
    H, W = t.shape; tf = t.astype(np.float32)
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap
    if blank.sum() < 20000 or (t >= 128).sum() < 500: print('skip', wn, flush=True); continue
    B, wsum = background(sv, blank); okB = wsum > .05
    # the painter lab extension (disclosed): in thick-stroke cores the sigma-12 support is < .05 (D1 leaves them out); there the background is the
    # sigma-36 normalised convolution of the same blank px, blended by the sigma-12 support, so a planted letter has no hole in its core.
    SB0 = SB; SB = 36.0; B36, w36 = background(sv, blank); SB = SB0
    al = np.clip(wsum / .05, 0, 1)[None]; B = al * B + (1 - al) * B36; okB = w36 > .02; R = sv - B
    pv = sv[6:22][:, pap]; spread = float(np.percentile(pv, 99) - np.percentile(pv, 1))
    ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    anyink = t >= 64; inner = np.zeros((H, W), bool); inner[MARGIN:H - MARGIN, MARGIN:W - MARGIN] = True
    objs = ndi.find_objects(lab); k = 0
    _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True); nearest = lab[iy, ix]   # nearest ink component per px
    for ci, sl in enumerate(objs, 1):
        if sl is None: continue
        y0, y1 = max(0, sl[0].start - DIL - 1), min(H, sl[0].stop + DIL + 1); x0, x1 = max(0, sl[1].start - DIL - 1), min(W, sl[1].stop + DIL + 1)
        m = lab[y0:y1, x0:x1] == ci
        if m.sum() < 150 or (y1 - y0) > 880 or (x1 - x0) > 880: continue   # whole-line blobs are not letters
        dist = ndi.distance_transform_edt(~m); dil = dist <= DIL
        if not inner[y0:y1, x0:x1][dil].all(): continue
        sup = (pap & okB)[y0:y1, x0:x1][dil].mean()
        if sup < .98: continue
        other = anyink[y0:y1, x0:x1] & (nearest[y0:y1, x0:x1] != ci) & dil   # t >= 64 px whose nearest ink component is not c
        Wt = np.clip((DIL - dist) / TAPER, 0, 1).astype(np.float32)                       # outer taper
        ob = ndi.binary_dilation(other, iterations=3); Wo = 1 - cv2.GaussianBlur(ob.astype(np.float32), (0, 0), 1.5)
        Wgt = (Wt * np.clip(Wo, 0, 1) * dil).astype(np.float32)
        edt = ndi.distance_transform_edt(m); rid = m & (edt >= ndi.maximum_filter(edt, 3)) & (edt >= 1)
        tm = float(np.median(tf[y0:y1, x0:x1][m])); wid = float(2 * np.median(edt[rid])) if rid.any() else 0.0
        dlc = dil & (Wgt.astype(np.float16) > 0)   # v3: = gen's dl (dil & stored weight > 0)
        Rc = ((sv[:, y0:y1, x0:x1] - lowpass_t(sv, dlc, y0, x0, 12.0)) * Wgt[None]).astype(np.float16)   # v3: residual vs the compose estimator
        name = f'{wn}_c{ci}'
        np.savez_compressed(f'{OUTD}/{name}.npz', R=Rc, mask=m, tv=np.where(dil, t[y0:y1, x0:x1], 0).astype(np.uint8), other=other, dil=dil,
                            weight=Wgt.astype(np.float16), strength=strat(tm), tmed=tm, width=wid, seg=seg, win=wn, y0=y0, x0=x0, spread=spread)
        index.append(dict(name=name, seg=seg, win=wn, strength=strat(tm), tmed=tm, width=wid, npx=int(m.sum()), h=int(y1 - y0), w=int(x1 - x0),
                          other_frac=float(other.mean()), spread=spread)); k += 1
    print('done', wn, 'components', k, flush=True)
json.dump(dict(doc=__doc__, d1root=ROOT, n=len(index), items=index), open(f'{OUTD}/INDEX.json', 'w'), indent=0)
from collections import Counter
print('TOTAL', len(index), Counter(i['strength'] for i in index))
