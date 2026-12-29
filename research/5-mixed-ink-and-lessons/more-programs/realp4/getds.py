import json, os, hashlib, urllib.request, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
D = json.load(open('out/LIST_DS.json')); H = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; t = time.time()
J = [(s, k, z, f"dl_maps/{s}__{'mrg' if 'mrg20736' in k else 'new'}.jpg") for s, v in D.items() for k, z in v if 'new_canon' in k or 'mrg20736' in k]
def g(q):
    s, k, z, f = q
    if os.path.exists(f) and os.path.getsize(f) == z: return None
    for i in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(H + urllib.parse.quote(k), headers={'User-Agent': 'generic-client'}), timeout=120); b = r.read(); e = r.headers['ETag'].strip('"'); m = hashlib.md5(b).hexdigest(); assert len(b) == z and ('-' in e or m == e); open(f, 'wb').write(b); return f'{k}\t{z}\t{m}\t{e}'
        except Exception as x: err = x; time.sleep(1 + i)
    return f'FAILED {k} {err}'
with ThreadPoolExecutor(12) as ex: R = [r for r in ex.map(g, sorted(J, key=lambda q: -q[2])) if r]
open('out/DS_MD5.tsv', 'a').write('\n'.join(R) + '\n'); print('DONE', len(R), sum(r.startswith('FAILED') for r in R), 'failed', round(time.time() - t), 's')
