"""lab p4build fetch (the lead 12:3x allowance, two sets ONLY): (a) the 8 teacher TIFs (VC model PLACE on volume PLACE), (b) the 8 segments' tifxyz meshes on the same volume.
Public anonymous GET from the same host as the CT; each set into its own new T9 folder; rate-limited to RATE bytes/s; md5 = ETag per file (single-part ETags; a multipart ETag is recorded and flagged, then checked by size only).
"""
import sys, os, re, time, json, hashlib, urllib.request, urllib.parse, xml.etree.ElementTree as ET
HOST = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; RATE = 1.0e6
SEGS = ['PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE']
FORBID = re.compile(r'HELD|GUARD|LIST_ec5|LIST_153|0841|1667|PHerc0211|PHerc211', re.I)
WHAT = sys.argv[1]; assert WHAT in ('teacher', 'meshes'); OUT = f'DISK/paris4_places/{WHAT}'; LOG = f'LABS/p4build/fetch_{WHAT}.tsv'
def keys():
    if WHAT == 'teacher':
        return [f'PHercParis4/segments/{s}/ink-detection/PHercParis4-{s}-2.4um-0.22m-78keV-volume-PLACE-PLACE-new_canon_autoresearch_recipe-tile256-stride128.tif' for s in SEGS]
    ks = []
    for s in SEGS:
        pre = f'PHercParis4/segments/{s}/mesh/{s}-on-PLACE-2.4um.tifxyz/'; tok = None
        while True:
            q = dict({'list-type': '2', 'prefix': pre}, **({'continuation-token': tok} if tok else {}))
            x = ET.fromstring(urllib.request.urlopen(HOST + '?' + urllib.parse.urlencode(q), timeout=60).read()); ns = {'s': x.tag.split('}')[0][1:]}
            ks += [c.find('s:Key', ns).text for c in x.findall('s:Contents', ns)]
            if x.find('s:IsTruncated', ns).text != 'true': break
            tok = x.find('s:NextContinuationToken', ns).text
    return ks
def head(k):
    r = urllib.request.urlopen(urllib.request.Request(HOST + urllib.parse.quote(k), method='HEAD'), timeout=60); return int(r.headers['Content-Length']), r.headers['ETag'].strip('"')
def get(k, path, n):
    h = hashlib.md5(); t0 = time.time(); got = 0; tmp = path + '.part'
    with urllib.request.urlopen(HOST + urllib.parse.quote(k), timeout=120) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(1 << 18)
            if not b: break
            f.write(b); h.update(b); got += len(b); lag = got / RATE - (time.time() - t0)
            if lag > 0: time.sleep(lag)
    assert got == n, f'{k}: {got} of {n} bytes'; os.replace(tmp, path); return h.hexdigest()
def s3etag(path, e):
    """recompute a multipart ETag from the file, trying the usual part sizes; '' if none matches"""
    n = int(e.split('-')[1])
    for mb in (8, 16, 5, 10, 32, 64, 100):
        ps = mb << 20; sz = os.path.getsize(path)
        if not (ps * (n - 1) < sz <= ps * n): continue
        hs = []
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(ps), b''): hs.append(hashlib.md5(b).digest())
        if f'{hashlib.md5(b"".join(hs)).hexdigest()}-{len(hs)}' == e: return f'etag-multipart-{mb}MiB'
    return ''
def main():
    K = keys(); assert K and not any(FORBID.search(k) for k in K)
    H = [(k,) + head(k) for k in K]; tot = sum(n for _, n, _ in H)
    print(f'{WHAT}: {len(H)} files, {tot / 1e9:.3f} GB', flush=True)
    if '--list' in sys.argv:
        for k, n, e in H: print(n, e, k)
        return
    os.makedirs(OUT, exist_ok=True); done = {l.split('\t')[0] for l in open(LOG)} if os.path.exists(LOG) else set()
    for k, n, e in H:
        if k in done: continue
        p = f'{OUT}/{k.split("/segments/")[1]}'; os.makedirs(os.path.dirname(p), exist_ok=True); m = get(k, p, n)
        ok = 'md5=etag' if m == e else ((s3etag(p, e) or 'MISMATCH') if '-' in e else 'MISMATCH')
        open(LOG, 'a').write(f'{k}\t{n}\t{m}\t{e}\t{ok}\n'); print(time.strftime('%T'), ok, n, k, flush=True)
        if ok == 'MISMATCH': os.rename(p, p + '.BAD'); sys.exit(f'md5 mismatch {k}')
    print('DONE', WHAT, flush=True)
if __name__ == '__main__': main()
