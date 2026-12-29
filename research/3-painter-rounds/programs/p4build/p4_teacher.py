"""lab p4build step 3b: the TEACHER map of one Paris4 segment on the 9.362 um canvas (TEACHER.md 0ae91c5e section 3).
Input: the VC ink-detection TIF of model PLACE on volume PLACE (2.4 um, level-0 canvas), fetched by p4_fetch.py (md5 = ETag, list fetch_teacher.tsv).
Resize = area average to the canvas (H, W) of p4_resample.py, i.e. cv2.INTER_AREA's weights (as READERWORK8 fetch_train did for the pack), computed in row strips with
separable sparse weights so the 4 GB cap holds; checked against cv2.resize INTER_AREA on a crop of the same image before use. The TIF is read as data only (tifffile, zarr view).
Refused: a TIF whose shape is not the level-0 canvas (zattrs canvas_size) or whose dtype is not uint8 -> the segment is not built.
"""
import sys, os, json, hashlib, time
import numpy as np, cv2, tifffile, zarr, scipy.sparse as sp
cv2.setNumThreads(1)
SEG = sys.argv[1]; T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); VS = 9.362
KEY = f'PHercParis4/segments/{SEG}/ink-detection/PHercParis4-{SEG}-2.4um-0.22m-78keV-volume-PLACE-PLACE-new_canon_autoresearch_recipe-tile256-stride128.tif'
def log(*a): print(time.strftime('%T'), *a, flush=True)
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def area_w(n_in, n_out):
    """(n_out x n_in) area-average weights: output cell k covers input [k*s, (k+1)*s), s = n_in / n_out (cv2 INTER_AREA for a non-integer shrink)"""
    s = n_in / n_out; r, c, v = [], [], []
    for k in range(n_out):
        a, b = k * s, (k + 1) * s
        for i in range(int(np.floor(a)), min(n_in, int(np.ceil(b)))):
            w = min(b, i + 1) - max(a, i)
            if w > 1e-12: r.append(k); c.append(i); v.append(w / s)
    return sp.csr_matrix((v, (r, c)), shape=(n_out, n_in), dtype=np.float64)
def main():
    row = [l.rstrip('\n').split('\t') for l in open(f'{HERE}/fetch_teacher.tsv') if l.startswith(KEY + '\t')]
    assert len(row) == 1 and row[0][4] in ('md5=etag',) + tuple(f'etag-multipart-{m}MiB' for m in (8, 16, 5, 10, 32, 64, 100)), f'teacher not verified: {row}'
    path = f'{T9}/teacher/{KEY.split("/segments/")[1]}'; m = md5f(path); assert m == row[0][2], 'file md5 differs from the fetch log'
    RS = json.load(open(f'{HERE}/RESAMPLE_{SEG}.json')); H, W = RS['H'], RS['W']
    zt = json.load(open(f'{T9}/meta/{SEG}/zattrs.json')); W0, H0 = zt['canvas_size']
    tf = tifffile.TiffFile(path); pg = tf.pages[0]; info = dict(shape=list(pg.shape), dtype=str(pg.dtype), tiled=bool(pg.is_tiled), compression=str(pg.compression), pages=len(tf.pages))
    log(SEG, 'TIF', info, 'canvas', (H0, W0), '->', (H, W))
    rec = dict(seg=SEG, key=KEY, md5=m, tif=info, canvas0=[H0, W0], canvas=[H, W], code=md5f(os.path.abspath(__file__)))
    if tuple(pg.shape[:2]) != (H0, W0) or pg.dtype != np.uint8 or pg.ndim != 2:
        rec['refused'] = 'shape or dtype'; json.dump(rec, open(f'{HERE}/TEACHER_{SEG}.json', 'w'), indent=1); log('REFUSED', rec['refused']); sys.exit(2)
    Z = zarr.open(tifffile.imread(path, aszarr=True), mode='r'); Ay, Ax = area_w(H0, H), area_w(W0, W).T.tocsc()
    # check against cv2 INTER_AREA on a crop whose size is an exact multiple of the cell (so both use the same cells)
    s = H0 / H; n = 50; y_a = int(H * .4); ya, yb = int(round(y_a * s)), int(round((y_a + n) * s)); xa = int(W * .4); x0a, x0b = int(round(xa * W0 / W)), int(round((xa + n) * W0 / W))
    crop = np.asarray(Z[ya:yb, x0a:x0b]); ref = cv2.resize(crop, (n, n), interpolation=cv2.INTER_AREA).astype(float)
    mine = area_w(yb - ya, n) @ crop.astype(np.float64) @ area_w(x0b - x0a, n).T.toarray(); rec['check_vs_cv2'] = dict(max_abs=float(np.abs(np.rint(mine) - ref).max()), mean_abs=float(np.abs(np.rint(mine) - ref).mean()))
    log('check vs cv2 INTER_AREA on a', n, 'x', n, 'crop:', rec['check_vs_cv2']); assert rec['check_vs_cv2']['max_abs'] <= 1, 'area weights differ from INTER_AREA'
    out = np.lib.format.open_memmap(f'{T9}/build/{SEG}/teacher_9362.npy', 'w+', np.uint8, (H, W)); B = 256
    for k0 in range(0, H, B):
        k1 = min(H, k0 + B); blk = Ay[k0:k1]; c = blk.indices; i0, i1 = int(c.min()), int(c.max()) + 1
        src = np.asarray(Z[i0:i1, :]).astype(np.float32); o = (blk[:, i0:i1] @ src) @ Ax          # (rows x W0) then (W0 x W)
        out[k0:k1] = np.clip(np.rint(o), 0, 255).astype(np.uint8)
    out.flush(); rec['md5_teacher_9362'] = md5f(f'{T9}/build/{SEG}/teacher_9362.npy'); del out
    json.dump(rec, open(f'{HERE}/TEACHER_{SEG}.json', 'w'), indent=1); log(SEG, 'teacher written', rec['md5_teacher_9362'])
if __name__ == '__main__': main()
