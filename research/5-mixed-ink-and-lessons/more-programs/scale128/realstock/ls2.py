import re, urllib.request, json, sys; sys.path.insert(0, '.')
from concurrent.futures import ThreadPoolExecutor
B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; UA = {'User-Agent': 'generic-client'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30).read()
def ls(prefix, n=1000):
    t = get(f'{B}/?list-type=2&prefix={urllib.request.quote(prefix)}&max-keys={n}&delimiter=/').decode(); return [x for x in re.findall(r'<Prefix>([^<]+)</Prefix>', t) if x != prefix], [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', t)]
def shape(z):
    for k in (z + '0/.zarray', z + '0/zarr.json', z + '.zarray', z + 'zarr.json'):
        try: return json.loads(get(f'{B}/{urllib.request.quote(k)}'))['shape']
        except Exception: pass
def one(s):
    o = dict(seg=s.split('/')[-2], scroll=s.split('/')[0]); sub = {x[len(s):].strip('/') for x in ls(s)[0]}
    if 'ink-detection' in sub: p, k = ls(s + 'ink-detection/'); o['ink'] = [x.split('/')[-1] for x, z in k] + [x.split('/')[-2] for x in p]
    if 'surface-volumes' in sub: o['sv'] = {x.split('/')[-2]: shape(x) for x in ls(s + 'surface-volumes/')[0]}
    o['labels'] = 'ink-labels' in sub; return o
top = [x for x in ls('')[0]]; print(len(top), 'top folders:', [x.strip('/') for x in top][:60]); W = []
with ThreadPoolExecutor(8) as ex:
    segs = [y for r in ex.map(lambda t: ls(t + 'segments/')[0], top) for y in r]; print(len(segs), 'segments in all'); W = list(ex.map(one, segs))
json.dump(W, open('all.json', 'w')); from collections import defaultdict
D = defaultdict(list); [D[w['scroll']].append(w) for w in W]
for k, v in sorted(D.items(), key=lambda q: -len(q[1])): print(k, len(v), 'segments;', sum(bool(w.get('ink')) for w in v), 'with an ink map;', sum(w['labels'] for w in v), 'with hand labels;', sum(bool(w.get('sv')) for w in v), 'with surface volumes')
