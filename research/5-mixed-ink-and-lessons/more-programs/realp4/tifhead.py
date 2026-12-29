import json, struct, urllib.request, urllib.parse, sys, time
from concurrent.futures import ThreadPoolExecutor
H = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def rng(k, a, b): return urllib.request.urlopen(urllib.request.Request(H + urllib.parse.quote(k), headers={'Range': f'bytes={a}-{b-1}', 'User-Agent': 'generic-client'}), timeout=60).read()
SZ = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 11: 4, 12: 8, 16: 8}
def head(k):
    b = rng(k, 0, 16); e = '<' if b[:2] == b'II' else '>'; big = struct.unpack(e + 'H', b[2:4])[0] == 43
    o = struct.unpack(e + ('Q' if big else 'I'), b[8:16] if big else b[4:8])[0]; d = rng(k, o, o + 4096)
    n = struct.unpack(e + ('Q' if big else 'H'), d[:8 if big else 2])[0]; p = 8 if big else 2; w = 20 if big else 12; T = {}
    for i in range(n):
        q = d[p + i * w:p + (i + 1) * w]; t, ty = struct.unpack(e + 'HH', q[:4]); c = struct.unpack(e + ('Q' if big else 'I'), q[4:12] if big else q[4:8])[0]; v = q[12:] if big else q[8:]
        T[t] = (ty, c, struct.unpack(e + {3: 'H', 4: 'I', 16: 'Q'}.get(ty, 'I'), v[:{3: 2, 4: 4, 16: 8}.get(ty, 4)])[0])
    return e, big, T
if __name__ == '__main__':
    J = json.load(open('out/LIST_P4.json')); names = {256: 'W', 257: 'H', 258: 'bits', 259: 'comp', 322: 'tw', 323: 'th', 278: 'rps', 324: 'toff', 273: 'soff', 279: 'scnt', 325: 'tcnt', 317: 'pred', 339: 'fmt'}
    K = [k for s in sorted(J) if '0701' in s[:8] or '0623' in s[:8] or s[:4] == '2023' for k, z in J[s]['mesh'] if 'PLACE' in k and k.endswith('/x.tif')]; K = K[:1] + K[12:13] + K[-3:]
    t = time.time()
    with ThreadPoolExecutor(5) as ex: R = list(ex.map(head, K)); M = list(ex.map(lambda k: rng(k.replace('x.tif', 'meta.json'), 0, 3000), K))
    for k, (e, b, T), m in zip(K, R, M): print(k.split('/')[2], e, 'big' if b else '', {names[t]: v for t, v in T.items() if t in names}); print('   ', m[:400])
    print(round(time.time() - t, 1), 's')
