"""lab p4build parallel fetch (the lead 13:2x: phone data, no rate cap, 16-24 connections). Same two sets and keys as p4_fetch.py; same log format (fetch_<set>.tsv), same checks:
md5 = ETag for single-part objects, the multipart ETag recomputed from the file otherwise. Files are fetched in 8 MiB ranged parts by a pool of THREADS connections, written at their offsets.
"""
import sys, os, time, hashlib, urllib.request, urllib.parse, concurrent.futures as cf
sys.argv = [sys.argv[0]] + sys.argv[1:]; WHAT = sys.argv[1]; TH = int(sys.argv[2]) if len(sys.argv) > 2 else 20
import importlib.util; sp = importlib.util.spec_from_file_location('pf', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p4_fetch.py')); F = importlib.util.module_from_spec(sp); sys.argv = ['p4_fetch.py', WHAT]; sp.loader.exec_module(F)
PART = 8 << 20
def md5s(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def rng(k, a, b, tries=8):
    for t in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(F.HOST + urllib.parse.quote(k), headers={'Range': f'bytes={a}-{b}'}), timeout=60); d = r.read()
            if len(d) == b - a + 1: return d
        except Exception as e: err = e
        time.sleep(min(2 * (t + 1), 10))
    raise RuntimeError(f'range failed {k} {a}-{b}')
def main():
    K = F.keys(); assert K and not any(F.FORBID.search(k) for k in K); H = [(k,) + F.head(k) for k in K]
    done = {l.split('\t')[0] for l in open(F.LOG)} if os.path.exists(F.LOG) else set(); todo = [h for h in H if h[0] not in done]
    print(time.strftime('%T'), WHAT, len(todo), 'files to fetch,', round(sum(n for _, n, _ in todo) / 1e9, 3), 'GB,', TH, 'connections', flush=True)
    jobs = []
    for k, n, e in todo:
        p = f'{F.OUT}/{k.split("/segments/")[1]}'; os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + '.part', 'wb') as f: f.truncate(n)
        jobs += [(k, p, a, min(n, a + PART) - 1) for a in range(0, n, PART)]
    left = {k: sum(1 for j in jobs if j[0] == k) for k, _, _ in todo}; meta = {k: (n, e) for k, n, e in todo}
    def one(j):
        k, p, a, b = j; d = rng(k, a, b)
        with open(p + '.part', 'r+b') as f: f.seek(a); f.write(d)
        return k, p
    with cf.ThreadPoolExecutor(TH) as ex:
        for fu in cf.as_completed([ex.submit(one, j) for j in jobs]):
            k, p = fu.result(); left[k] -= 1
            if left[k] == 0:
                n, e = meta[k]; os.replace(p + '.part', p); m = md5s(p)
                ok = 'md5=etag' if m == e else ((F.s3etag(p, e) or 'MISMATCH') if '-' in e else 'MISMATCH')
                open(F.LOG, 'a').write(f'{k}\t{n}\t{m}\t{e}\t{ok}\n'); print(time.strftime('%T'), ok, n, k, flush=True)
                if ok == 'MISMATCH': os.rename(p, p + '.BAD'); print('MISMATCH', k, flush=True)
    bad = [l for l in open(F.LOG) if 'MISMATCH' in l]; print('DONE' if not bad else 'FAILED', WHAT, flush=True); sys.exit(1 if bad else 0)
if __name__ == '__main__': main()
