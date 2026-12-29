"""lab p4build CT fill fetch (the test rules; the lead 14:09 allowance): every level-2 CT chunk that touches a BUILT window's source extent (BUILD.json 322e45c5, same extent rule as
p4_resample.region) and is not on disk yet. Same host and key layout as lab places's paris4_fetch.py; md5 = ETag (single-part, 1 785 856 B); a server 403 / 404 is recorded as MISSING_404
(read as fill 0). Writes into DISK/paris4_places/ct/<seg>/2/0/<i>/<j>, list DISK/paris4_places/MD5S_PARIS4_FILL.tsv (same columns as MD5S_PARIS4.tsv).
Bytes only, never executed. --touched: instead of the built windows, every grid window that touched downloaded CT in the first resample (the lead 14:1x: the window set may change only by the filed rules on FULL CT).
"""
import sys, os, json, time, hashlib, urllib.request, urllib.parse, urllib.error, concurrent.futures as cf
import numpy as np
HOST = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; T9 = 'DISK/paris4_places'; HERE = os.path.dirname(os.path.abspath(__file__)); N = 109 * 128 * 128; VS = 9.362
OUT = f'{T9}/MD5S_PARIS4_FILL.tsv'; TH = int([a for a in sys.argv[1:] if a.isdigit()][0]) if any(a.isdigit() for a in sys.argv[1:]) else 24
ZK = {l.split()[0]: l.split()[1] for l in open('LABS/places/paris4_segs.tsv') if l.strip()}
def listed():
    s = set()
    for f in (f'{T9}/MD5S_PARIS4.tsv', OUT):
        if os.path.exists(f):
            for l in open(f):
                q = l.rstrip('\n').split('\t'); s.add((q[0], q[1]))
    return s
def need():
    have = listed(); want = set()
    if '--touched' in sys.argv:                                                         # every grid window that touched downloaded CT in the first resample (RESAMPLE_<seg>.json, first-run records kept in old/ for segs 1-2 are identical)
        ws = [w | dict(seg=json.load(open(f))['seg']) for f in sorted(__import__('glob').glob(f'{HERE}/RESAMPLE_*.json')) for w in json.load(open(f))['windows'].values()]
    else: ws = json.load(open(f'{HERE}/BUILD.json'))['windows']
    for w in ws:
        z = json.load(open(f"{T9}/meta/{w['seg']}/zarray2.json")); _, H2, W2 = z['shape']; R = VS / 9.6
        ys = (np.arange(w['y0'], w['y0'] + 1024) + .5) * R - .5; xs = (np.arange(w['x0'], w['x0'] + 1024) + .5) * R - .5
        ya, yb = max(0, int(np.floor(ys[0]))), min(H2 - 1, int(np.ceil(ys[-1])) + 1); xa, xb = max(0, int(np.floor(xs[0]))), min(W2 - 1, int(np.ceil(xs[-1])) + 1)
        for ci in range(ya // 128, yb // 128 + 1):
            for cj in range(xa // 128, xb // 128 + 1):
                k = (w['seg'], f'2/0/{ci}/{cj}')
                if k not in have: want.add(k)
    return sorted(want)
def one(sk):
    s, k = sk; url = HOST + urllib.parse.quote(ZK[s].rstrip('/') + '/' + k)
    for t in range(8):
        try:
            r = urllib.request.urlopen(url, timeout=60); d = r.read(); e = r.headers['ETag'].strip('"')
            if len(d) != N: raise RuntimeError(f'{len(d)} bytes')
            m = hashlib.md5(d).hexdigest()
            if m != e: raise RuntimeError('md5 != ETag')
            p = f'{T9}/ct/{s}/{k}'; os.makedirs(os.path.dirname(p), exist_ok=True); open(p + '.part', 'wb').write(d); os.replace(p + '.part', p); return f'{s}\t{k}\t{N}\t{m}\t{e}\n'
        except urllib.error.HTTPError as x:
            if x.code in (403, 404): return f'{s}\t{k}\t0\tMISSING_404\t-\n'
        except Exception: pass
        time.sleep(min(2 * (t + 1), 10))
    raise RuntimeError(f'failed {s} {k}')
def main():
    W = need(); print(time.strftime('%T'), len(W), 'chunks to fetch,', round(len(W) * N / 1e9, 3), 'GB at most', flush=True)
    if '--list' in sys.argv: return
    n = 0
    with cf.ThreadPoolExecutor(TH) as ex, open(OUT, 'a') as f:
        for r in ex.map(one, W):
            f.write(r); f.flush(); n += 1
            if n % 500 == 0: print(time.strftime('%T'), n, flush=True)
    print(time.strftime('%T'), 'DONE', n, flush=True)
if __name__ == '__main__': main()
