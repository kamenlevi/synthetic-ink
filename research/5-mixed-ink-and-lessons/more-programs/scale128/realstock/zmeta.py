import re, urllib.request, json, sys
B = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; UA = {'User-Agent': 'generic-client'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30).read()
def ls(prefix, delim='/', n=1000, tok=None):
    t = get(f'{B}/?list-type=2&prefix={urllib.request.quote(prefix)}&max-keys={n}' + (f'&delimiter={delim}' if delim else '') + (f'&continuation-token={urllib.request.quote(tok, safe="")}' if tok else '')).decode(); m = re.search(r'<NextContinuationToken>([^<]+)<', t); return [x for x in re.findall(r'<Prefix>([^<]+)</Prefix>', t) if x != prefix], [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', t)], m.group(1) if m else None
if __name__ == '__main__':
    s = 'PHercParis4/segments/PLACE/'
    for sub in ('surface-volumes/', 'ink-detection/', 'ink-labels/', 'mesh/', 'surface-renders/'):
        p, k, _ = ls(s + sub); print(sub, [x[len(s) + len(sub):] for x in p], [(x[len(s) + len(sub):], z) for x, z in k])
    z = s + 'surface-volumes/' + [x for x in ls(s + 'surface-volumes/')[0] if '2.4um' in x][0].split('/')[-2] + '/'; p, k, _ = ls(z); print('levels', [x[len(z):] for x in p], [x[len(z):] for x, _ in k])
    for l in range(6):
        try: m = json.loads(get(f'{B}/{urllib.request.quote(z)}{l}/.zarray')); print(l, m['shape'], m['chunks'], m.get('compressor'), m.get('dimension_separator'))
        except Exception as e: print(l, e)
    q = ls(z + '5/', delim='', n=12)[1]; print('level 5 keys', [(a[len(z):], b) for a, b in q])
    d = [x for x in ls(s + 'ink-detection/')[0] if 'ink3d' in x][0]; p, k, _ = ls(d); print('ink3d', d[len(s):], [x[len(d):] for x in p][:8])
    for l in range(6):
        try: m = json.loads(get(f'{B}/{urllib.request.quote(d)}{l}/.zarray')); print(l, m['shape'], m['chunks'])
        except Exception as e: print(l, str(e)[:60])
