"""the painter lab blank twins (D4 matched negatives, D4_DATA_SPEC 'Controls added 15 Dec'): for every component of a bank built by code/cbank.py,
a residual of the SAME footprint (dil, weight) cut from teacher-BLANK papyrus of the SAME window with the SAME background estimator
(sigma-12 normalised convolution of blank px, sigma-36 core fallback, as cbank.py), at a seeded random position whose whole footprint lies on
blank & supported & inner px (blank = t <= 64, >= 8 px from t >= 64, papyrus; same definition as cbank.py). Planting a twin with gen.py's
replace step gives the planting artefacts WITHOUT ink (r2diag Drb: argus3 does not respond to such twins).

Reserve md5 asserted; reserved / DEV segments refused (bank items were already checked by cbank.py; re-checked here)."""
import os, sys, json, glob, hashlib, zlib
import numpy as np, cv2
from scipy import ndimage as ndi
A8 = 'LABS/READERWORK/ds'
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}
ROOT, BANK, OUTD = sys.argv[1:4]; os.makedirs(OUTD, exist_ok=True)
I = json.load(open(f'{BANK}/INDEX.json')); NPZ = I.get('npz_dir', BANK); items = I['items']
MARGIN = 72; TRIES = 400
def background(sv, ok, sb):
    w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sb); B = np.empty(sv.shape, np.float32)
    for l in range(sv.shape[0]): B[l] = cv2.GaussianBlur(sv[l] * ok, (0, 0), sb) / np.maximum(w, 1e-3)
    return B, w
bywin = {}
for it in items: assert it['seg'] not in RES; bywin.setdefault(it['win'], []).append(it)
out = []; miss = 0
for wn in sorted(bywin):
    wd = f'{ROOT}/{wn}'; sv = np.load(f'{wd}/sv.npy').astype(np.float32); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool)
    H, W = t.shape; near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap
    B12, w12 = background(sv, blank, 12.0); B36, w36 = background(sv, blank, 36.0)
    al = np.clip(w12 / .05, 0, 1)[None]; B = al * B12 + (1 - al) * B36; R = sv - B
    inner = np.zeros((H, W), bool); inner[MARGIN:H - MARGIN, MARGIN:W - MARGIN] = True
    good = blank & (w36 > .02) & inner
    for it in bywin[wn]:
        with np.load(f'{NPZ}/{it["name"]}.npz', allow_pickle=False) as z:
            dil = z['dil'].astype(bool); wgt = z['weight'].astype(np.float32)
        h, w = dil.shape; rng = np.random.default_rng(zlib.crc32(f'BT|{it["name"]}'.encode())); pos = None
        if h < H and w < W:
            for _ in range(TRIES):
                y0, x0 = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
                if good[y0:y0 + h, x0:x0 + w][dil].all(): pos = (y0, x0); break
        if pos is None: miss += 1; continue
        y0, x0 = pos; Rb = (R[:, y0:y0 + h, x0:x0 + w] * wgt[None]).astype(np.float16)
        np.savez_compressed(f'{OUTD}/{it["name"]}.npz', Rb=Rb, y0b=y0, x0b=x0)
        out.append(dict(name=it['name'], win=wn, seg=it['seg'], strength=it['strength'], y0b=y0, x0b=x0))
    print('done', wn, len(bywin[wn]), flush=True)
json.dump(dict(doc=__doc__, bank=BANK, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(), n=len(out), missing=miss, items=out),
          open(f'{OUTD}/INDEX.json', 'w'), indent=0)
print('TOTAL twins', len(out), 'missing', miss)
