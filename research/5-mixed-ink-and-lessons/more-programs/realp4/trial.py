"""trial.py: real fetch of the first windows of LIST_REAL2, and every ink map's header. Own folder, read as bytes."""
import sys, os, json, hashlib, shutil, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import p4pack as P; from concurrent.futures import ThreadPoolExecutor
L = json.load(open('out/LIST_REAL2.json')); bad = []
def head(p):
    for q in ('new', 'sec'):
        if p[q]:
            try: t = P.Tif(p[q], P.web); r = (t.H / p['canvas'][0], t.W / p['canvas'][1]); (abs(r[0] / r[1] - 1) < .002) or bad.append((p['seg'], q, 'shape', r))
            except SystemExit as e: bad.append((p['seg'], q, str(e)[-60:]))
if __name__ == '__main__':
    t = time.time(); list(ThreadPoolExecutor(8).map(head, L['pieces'])); print('maps with another format or shape:', bad, f'{time.time() - t:.0f} s', flush=True); no = {b[0] for b in bad if b[1] == 'new'}; print('listed windows on them', sum(L['pieces'][w['p']]['seg'] in no for w in L['windows']))
    n = int(sys.argv[1]); L['windows'] = L['windows'][:n]; shutil.copy('out/MASKS_REAL2.npz', 'trial/'); json.dump(L, open('trial/L.json', 'w')); os.path.isdir('trial/o') and shutil.rmtree('trial/o'); t = time.time(); P.fetch('trial/L.json', hashlib.md5(open('trial/L.json', 'rb').read()).hexdigest(), 'trial/o', procs=1); F = json.load(open('trial/o/FETCHED.json')); [print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in w.items() if k not in ('md5_t', 'by', 'bx')}) for w in F['windows']]
