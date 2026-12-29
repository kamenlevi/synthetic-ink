"""lsmesh.py (lab realp4): list mesh and ink-map files of every Paris 4 piece in the public bucket (names and sizes only, nothing fetched)."""
import re, json, sys, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'
def ls(prefix):
    out, tok = [], None
    while True:
        u = f'{B}/?list-type=2&max-keys=1000&prefix={urllib.parse.quote(prefix)}' + (f'&continuation-token={urllib.parse.quote(tok, safe="")}' if tok else '')
        t = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'generic-client'}), timeout=60).read().decode()
        out += [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', t, re.S)]
        m = re.search(r'<NextContinuationToken>([^<]+)<', t); tok = m.group(1) if m else None
        if not tok: return out
segs = [r['seg'] for r in json.load(open('../scale128/realstock/inkmeter.json')) if r['sc'] == 'PHercParis4']
def one(s):
    p = f'PHercParis4/segments/{s}/'
    return s, dict(mesh=ls(p + 'mesh/'), ink=[x for x in ls(p + 'ink-detection/') if x[0].endswith('.tif')])
with ThreadPoolExecutor(6) as ex: R = dict(ex.map(one, segs))
json.dump(R, open('out/LIST_P4.json', 'w'), indent=0)
for s, r in sorted(R.items()):
    tx = [(k.split('/mesh/')[1], z) for k, z in r['mesh'] if 'PLACE' in k and '.tifxyz/' in k]
    print(s[:45], 'tifxyz MB', round(sum(z for _, z in tx) / 1e6, 1), [k.split('/')[-1] for k, _ in tx][:5], '| ink', [k.split('volume-')[-1][:60] for k, _ in r['ink']])
print('total tifxyz GB', sum(z for r in R.values() for k, z in r['mesh'] if 'PLACE' in k and '.tifxyz/' in k) / 1e9)
