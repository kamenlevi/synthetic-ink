"""lab p4build step 3a: RESAMPLE one Paris4 segment's level-2 CT (and its hand labels) to the pack's recorded spacing, window by window, on the SPLIT_RULE grid.
TEACHER.md section 3 (filed): x-y bilinear on pixel centres, depth = 9.362 um box means of the 2.4 um profile, 28 layers centred on the stack, layers 6..22 kept, papyrus = layer 14 > 0.
Labels (inklabels, supervision, level 2) follow the same geometry by nearest neighbour. No teacher, no ink statistic, no reader, no count of letters.
A window is written if its papyrus share >= 50 % (the teacher half of the pack's window rule is applied later, in p4_windows.py). Not-downloaded chunks read as zeros (fetch5).
Every CT chunk used is md5-checked against MD5S_PARIS4.tsv (md5 = ETag). Downloaded data is read as bytes only (np.fromfile / zarr arrays), never executed.
(248) rebuild: chunks are listed from MD5S_PARIS4.tsv and MD5S_PARIS4_FILL.tsv; each kept window also saves <win>_miss.npy (packed bits: output px whose source chunk is not on disk).
"""
import sys, os, json, re, hashlib, time
import numpy as np, cv2, zarr
cv2.setNumThreads(1)
SEG = sys.argv[1]; T9 = 'DISK/paris4_places'; OUT = f'{T9}/build/{SEG}'; HERE = os.path.dirname(os.path.abspath(__file__))
FETCH5 = 'LABS/first_painters/data/cgen5/FETCH5_LIST.json'; FETCH5_MD5 = '0c39c2101a8555a7c5c71d799153912e'
LAB = ('DISK/Prizes_archive/Prizes_vesuvius_research_gp_pilot_regrow_DESIGN_1128_AHX_ideas_1203_O91_disk1215b/inksrc/dl_labels/PHercParis4/segments/'
       f'{SEG}/ink-labels/2.4um-volume-PLACE/20260918')
WIN, PITCH, NL_SRC, NL_OUT, L0, L1, PAPL = 1024, 1152, 109, 28, 6, 23, 14
def md5b(b): return hashlib.md5(b).hexdigest()
def md5f(p): return md5b(open(p, 'rb').read())
def log(*a): print(time.strftime('%T'), *a, flush=True)
# --- the pack's recorded voxel size, read from the pack's own fetch list ---
assert md5f(FETCH5) == FETCH5_MD5, 'FETCH5_LIST md5 changed'
F5 = json.load(open(FETCH5)); vs = {re.search(r'/surface-volumes/([0-9.]+)um-', w['sv']).group(1) for w in F5['windows']}
assert len(vs) == 1 and F5['layers'] == [L0, L1], (vs, F5['layers']); VS = float(vs.pop())                      # 9.362
# --- Paris4 source geometry, from the saved zarr metadata ---
za = json.load(open(f'{T9}/meta/{SEG}/zarray2.json')); zt = json.load(open(f'{T9}/meta/{SEG}/zattrs.json'))
sc = [d for d in zt['multiscales'][0]['datasets'] if d['path'] == '2'][0]['coordinateTransformations'][0]['scale']
assert za['shape'][0] == NL_SRC and za['chunks'] == [NL_SRC, 128, 128] and za['compressor'] is None and za['dtype'] == '|u1' and sc == [2.4, 9.6, 9.6], (za, sc)
DZ, DXY = sc[0], sc[1]; _, H2, W2 = za['shape']; H, W = round(H2 * DXY / VS), round(W2 * DXY / VS); R = VS / DXY
# --- downloaded chunks and their md5s ---
MD = {}
for lst in (f'{T9}/MD5S_PARIS4.tsv', f'{T9}/MD5S_PARIS4_FILL.tsv'):                                          # (248): the fill list is read too
    if not os.path.exists(lst): continue
    for l in open(lst):
        q = l.rstrip('\n').split('\t')
        if q[0] == SEG and len(q) >= 5 and q[3] == q[4]: MD[q[1]] = q[3]
have = {k for k in MD if os.path.getsize(f'{T9}/ct/{SEG}/{k}') == NL_SRC * 128 * 128}
HV = np.array([[f'2/0/{a}/{b}' in have for b in range(W2 // 128 + 1)] for a in range(H2 // 128 + 1)])
# --- depth weights: out layer j = 9.362 um box mean around (j - 13.5) * 9.362 um; source layer i at (i - 54) * 2.4 um ---
STEP = VS / DZ; WD = np.zeros((NL_OUT, NL_SRC), np.float64); NS = 16
for j in range(NL_OUT):
    c = (NL_SRC - 1) / 2 + (j - (NL_OUT - 1) / 2) * STEP
    for k in range(NS):
        s = float(np.clip(c - STEP / 2 + (k + .5) * STEP / NS, 0, NL_SRC - 1)); a = int(np.floor(s)); f = s - a; b = min(a + 1, NL_SRC - 1)
        WD[j, a] += (1 - f) / NS; WD[j, b] += f / NS
assert np.allclose(WD.sum(1), 1)
KEEP = list(range(L0, L1)); WDk = WD[KEEP + [PAPL]].astype(np.float32)                                         # 17 kept layers + the papyrus layer 14
def src_coords(n0, n):
    """level-2 source coordinates of output px n0 .. n0+n-1 (pixel centres)"""
    return (np.arange(n0, n0 + n) + .5) * R - .5
def region(y0, x0):
    """source block (109, hs, ws) covering window (y0, x0), its origin, and the window's share of output px whose source chunk is not downloaded"""
    ys, xs = src_coords(y0, WIN), src_coords(x0, WIN); ya, yb = max(0, int(np.floor(ys[0]))), min(H2 - 1, int(np.ceil(ys[-1])) + 1); xa, xb = max(0, int(np.floor(xs[0]))), min(W2 - 1, int(np.ceil(xs[-1])) + 1)
    blk = np.zeros((NL_SRC, yb - ya + 1, xb - xa + 1), np.uint8); used = {}
    for ci in range(ya // 128, yb // 128 + 1):
        for cj in range(xa // 128, xb // 128 + 1):
            k = f'2/0/{ci}/{cj}'
            if k not in have: continue
            b = open(f'{T9}/ct/{SEG}/{k}', 'rb').read(); assert md5b(b) == MD[k], f'md5 {k}'; used[k] = MD[k]
            a = np.frombuffer(b, np.uint8).reshape(NL_SRC, 128, 128); u0, v0 = ci * 128, cj * 128
            r0, r1, c0, c1 = max(ya, u0), min(yb + 1, u0 + 128), max(xa, v0), min(xb + 1, v0 + 128)
            blk[:, r0 - ya:r1 - ya, c0 - xa:c1 - xa] = a[:, r0 - u0:r1 - u0, c0 - v0:c1 - v0]
    cy = np.clip(np.rint(ys).astype(int), 0, H2 - 1) // 128; cx = np.clip(np.rint(xs).astype(int), 0, W2 - 1) // 128
    mm = ~HV[np.ix_(cy, cx)]; miss = mm.mean()                                                                  # mm: output px whose source chunk is not on disk (not fetched or server 404)
    return blk, ya, xa, ys - ya, xs - xa, used, float(miss), mm
def main():
    os.makedirs(OUT, exist_ok=True); code = md5f(os.path.abspath(__file__))
    sup = zarr.open(f'{LAB}/supervision.zarr', mode='r')['2']; ink = zarr.open(f'{LAB}/inklabels.zarr', mode='r')['2']; assert sup.shape == ink.shape == (H2, W2), (sup.shape, ink.shape, H2, W2)
    SUP, INK = np.asarray(sup[:]), np.asarray(ink[:]); lab_md5 = dict(supervision=md5b(SUP.tobytes()), inklabels=md5b(INK.tobytes()))
    grid = [(i, j) for i in range((H - WIN) // PITCH + 1) for j in range((W - WIN) // PITCH + 1)]
    rec = dict(seg=SEG, code=code, fetch5=FETCH5_MD5, VS=VS, src_scale=sc, H2=H2, W2=W2, H=H, W=W,
               spacing_xy_out=[H2 * DXY / H, W2 * DXY / W], spacing_xy_err=[abs(H2 * DXY / H / VS - 1), abs(W2 * DXY / W / VS - 1)],
               depth_step_src_layers=STEP, depth_step_um=STEP * DZ, depth_err=abs(STEP * DZ / VS - 1), depth_centres_src=[float((NL_SRC - 1) / 2 + (j - (NL_OUT - 1) / 2) * STEP) for j in range(NL_OUT)],
               labels=lab_md5, chunks_downloaded=len(have), grid=len(grid), windows={})
    log(SEG, 'canvas', H, W, 'grid', len(grid), 'downloaded chunks', len(have), 'xy spacing', rec['spacing_xy_out'], 'depth step', STEP)
    for (i, j) in grid:
        y0, x0 = i * PITCH, j * PITCH; blk, ya, xa, ry, rx, used, miss, mm = region(y0, x0)
        if not used: continue
        d = (WD.astype(np.float32) @ blk.reshape(NL_SRC, -1).astype(np.float32)).reshape(NL_OUT, *blk.shape[1:])      # all 28 layers
        mx, my = np.meshgrid(rx.astype(np.float32), ry.astype(np.float32))
        out = np.stack([cv2.remap(d[l], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for l in range(NL_OUT)])
        out = np.clip(np.rint(out), 0, 255).astype(np.uint8); sv, pap = out[KEEP], out[PAPL] > 0
        prof28 = [float(out[l][pap].mean()) if pap.any() else None for l in range(NL_OUT)]                              # for PROXIMITY_RULE 4(b)
        ny = np.clip(np.rint(src_coords(y0, WIN)).astype(int), 0, H2 - 1); nx = np.clip(np.rint(src_coords(x0, WIN)).astype(int), 0, W2 - 1)
        lab = ((INK[np.ix_(ny, nx)] > 0).astype(np.uint8) | ((SUP[np.ix_(ny, nx)] > 0).astype(np.uint8) << 1))     # bit 0 ink label, bit 1 supervised
        w = dict(i=i, j=j, y0=y0, x0=x0, pap=float(pap.mean()), not_downloaded=miss, chunks=used, kept=bool(pap.mean() >= .5), prof28=prof28)
        if w['kept']:
            n = f'P4_{SEG}_{i}_{j}'; np.save(f'{OUT}/{n}_sv.npy', sv); np.save(f'{OUT}/{n}_pap.npy', np.packbits(pap, axis=-1)); np.save(f'{OUT}/{n}_lab.npy', lab); np.save(f'{OUT}/{n}_miss.npy', np.packbits(mm, axis=-1))
            w.update(md5_sv17=md5b(sv.tobytes()), md5_pap=md5b(pap.tobytes()), md5_lab=md5b(lab.tobytes()), md5_miss=md5b(mm.tobytes()))
        rec['windows'][f'{i}_{j}'] = w
    rec['kept'] = sum(w['kept'] for w in rec['windows'].values()); json.dump(rec, open(f'{HERE}/RESAMPLE_{SEG}.json', 'w'), indent=1)
    log(SEG, 'windows touched', len(rec['windows']), 'kept (papyrus >= 50 %)', rec['kept'], 'RESAMPLE json md5', md5f(f'{HERE}/RESAMPLE_{SEG}.json'))
if __name__ == '__main__': main()
