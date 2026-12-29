"""lab ink0211 dl_twin.py: the public blocks of the 2.4 um surface volumes that hold lab fine's clear 0139 / 0814 patches (the test page). Data only, nothing executed; own folder; resumable. RUNS ONLY WITH GO_TWIN.txt on file.
"""
import os, sys, json, numpy as np, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
D = 'DISK/LAB_INK0211_twin_dl'; H = 'LABS/ink0211'; F = 'LABS/fine/big'; B = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
VOL = {'PHerc0139': '2.399um-0.22m-78keV-volume-PLACE.zarr', 'PHerc0814': '2.399um-0.22m-78keV-volume-PLACE.zarr'}
LONG = {(q['sample'], q['seg']): q['long'] for q in json.load(open('LABS/READERWORK/inv/SEGS_9UM.json'))}; W = {w['win']: w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}
R, PAD = 9.362 / 9.596, 90
def need(M, w):
    m = W[w]; C = set()
    for i in np.flatnonzero(M['win'] == w):
        for a in range(4):
            y, x = M['yx'][i, a]; c = lambda v: range(int((v - PAD) * R) // 128, int((v + PAD) * R) // 128 + 1); C |= {(p, q) for p in c(m['y0'] + y) for q in c(m['x0'] + x)}
    return sorted(C)
def get(url, n=109 * 128 * 128):
    for k in range(5):
        try:
            b = urllib.request.urlopen(url, timeout=60).read(); assert len(b) == n; return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None          # an empty block is not stored
            time.sleep(2 ** k)
        except Exception: time.sleep(2 ** k)
    raise SystemExit('download failed ' + url)
if __name__ == '__main__':
    assert os.path.exists(f'{H}/GO_TWIN.txt'), 'no yes on file'; M = np.load(f'{F}/FM_clearS.npz'); cnt = {w: int((M['win'] == w).sum()) for w in set(M['win'].tolist())}; L = sys.argv[2].split(',') if len(sys.argv) > 2 else sorted(cnt, key=lambda w: (-cnt[w], w))
    for w in L:
        f = f'{D}/{w}.npy'
        if os.path.exists(f) and os.path.exists(f'{D}/{w}_blocks.npy'): continue
        m = W[w]; sc = m['sample']; u = f"{B}{sc}/segments/{LONG[sc, m['seg']]}/surface-volumes/{VOL[sc]}/2"; za = json.loads(urllib.request.urlopen(u + '/.zarray', timeout=60).read()); assert za['chunks'] == [109, 128, 128] and za['compressor'] is None and za['order'] == 'C' and za['dtype'] == '|u1' and za['shape'][0] == 109, za; C = need(M, w); t = time.time()
        C = [c for c in C if c[0] * 128 < za['shape'][1] and c[1] * 128 < za['shape'][2]]
        with ThreadPoolExecutor(int(sys.argv[1])) as ex: got = list(ex.map(lambda c: get(f'{u}/0/{c[0]}/{c[1]}'), C))
        A = np.stack([np.frombuffer(d, np.uint8).reshape(109, 128, 128) if d else np.zeros((109, 128, 128), np.uint8) for d in got]); np.save(f + '.part.npy', A); os.replace(f + '.part.npy', f); np.save(f'{D}/{w}_blocks.npy', np.array(C)); print(w, len(C), 'blocks', round(A.nbytes / 1e6), 'MB', round(time.time() - t), 's, empty', sum(d is None for d in got), flush=True)
