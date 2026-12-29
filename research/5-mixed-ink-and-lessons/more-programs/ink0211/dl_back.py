"""lab ink0211 dl_back.py: 12 public 0139 windows in full depth (28 layers, 9.362 um, 113 keV: 0211's scan type), for the test page. Cell 0B's TRAINING half only. Plain reads of the public bucket, nothing executed, own folder, resumable. RUNS ONLY WITH GO_BACK.txt (the judge's yes).
"""
import os, sys, json, time, numpy as np, urllib.request
from concurrent.futures import ThreadPoolExecutor
D = 'DISK/LAB_INK0211_back_dl'; H = 'LABS/ink0211'; F = 'LABS/first_painters/'; B = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
Q = {(q['sample'], q['seg']): q for q in json.load(open('LABS/READERWORK/inv/SEGS_9UM.json'))}; W = {w['win']: w for w in json.load(open(f'{F}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']
def windows(n=12):
    """one window a segment, segments by number of bare px, labels only"""
    at = json.load(open(f'{F}/data/cgen5/pack/STORES.json'))['stores']; bare = lambda w: int((np.load(f'{F}/data/cgen5/pack/t_{at[w][0]}.npy', mmap_mode='r')[at[w][1]][::8, ::8] < 64).sum()); best = {}
    for w in sorted(x for x in C['train'] if '_0139_' in x): assert w not in C['test']; b = bare(w); s = W[w]['seg']; best[s] = max(best.get(s, (0, '')), (b, w))
    return [w for _, w in sorted(best.values(), reverse=True)[:n]]
def get(url):
    for k in range(5):
        try: return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
            time.sleep(2 ** k)
        except Exception: time.sleep(2 ** k)
    raise SystemExit('download failed ' + url)
if __name__ == '__main__':
    L = windows()
    if sys.argv[1] == 'list':
        z = json.loads(get(B + Q['PHerc0139', W[L[0]]['seg']]['sv'] + '0/.zarray')); print(L); print({k: z[k] for k in ('shape', 'chunks', 'dtype', 'compressor', 'order')}); sys.exit()
    assert os.path.exists(f'{H}/GO_BACK.txt'), 'no yes on file'; os.makedirs(D, exist_ok=True); import numcodecs
    for w in L:
        f = f'{D}/{w}.npy'
        if os.path.exists(f): continue
        u = B + Q['PHerc0139', W[w]['seg']]['sv'] + '0'; z = json.loads(get(u + '/.zarray')); assert z['chunks'] == [28, 128, 128] and z['dtype'] == '|u1' and z['order'] == 'C' and z['shape'][0] == 28; co = numcodecs.get_codec(z['compressor']) if z['compressor'] else None; sep = z.get('dimension_separator', '.'); y0, x0 = W[w]['y0'], W[w]['x0']; assert y0 % 128 == 0 and x0 % 128 == 0; t = time.time(); V = np.zeros((28, 1024, 1024), np.uint8); J = [(i, j) for i in range(8) for j in range(8)]
        with ThreadPoolExecutor(int(sys.argv[2])) as ex: R = list(ex.map(lambda c: get(f'{u}/' + sep.join(map(str, (0, y0 // 128 + c[0], x0 // 128 + c[1])))), J))
        for (i, j), b in zip(J, R):
            if b is not None: V[:, i * 128:i * 128 + 128, j * 128:j * 128 + 128] = np.frombuffer(co.decode(b) if co else b, np.uint8).reshape(28, 128, 128)
        import hashlib; assert hashlib.md5(V[6:23].tobytes()).hexdigest() == W[w]['md5_sv17'] or print('NOTE: layers 6-22 are not byte-equal to the pack (masked strips?)', w); np.save(f + '.part.npy', V); os.replace(f + '.part.npy', f); print(w, round(sum(len(b) for b in R if b) / 1e6), 'MB', round(time.time() - t), 's', flush=True)
