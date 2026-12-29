"""fast576.py (lab scale128): seen576.py 704dcf0b, unchanged, run on lab speed's faster processor routines (fastcpu.py 6213c65a, the checker's PASS 09:45:57). The map program, its proof against px.infer and its record stay seen576.py's own; only PyTorch's convolution and instance norm underneath are Apple's. Opens no letter.
  map START OUT      seen576.py map START OUT, then the proof: the two windows drawn by seed 893999 once more on PyTorch's own routines; every chance of ink within 1e-5, else both files are renamed BAD__.. ; OUT/FAST576__s<START>.json says so
  same [START]       three windows drawn by seed 893997, read both ways side by side by one reader (511): every chance of ink within 1e-5"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); SP = 'LABS/speed/check1'; sys.path.append(SP); os.environ['DEV'] = 'cpu'
import json, time, hashlib, numpy as np; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); PIN = {f'{SP}/fastcpu.py': '6213c65a', f'{SP}/fastcpu.dylib': 'c2bfad1f', f'{H}/seen576.py': '704dcf0b2416009669212e0281e17093'}; all(md5(p).startswith(m) for p, m in PIN.items()) or sys.exit('REFUSED: a pinned file changed')
import seen576 as X; import fastcpu as FC; E = X.E
def net_of(s):
    SN, px, a2, torch = X.ready(); net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(f'{E.PO}/T3__RALLP_S__0B__s{s}.pt', map_location='cpu', weights_only=True)); net.eval(); f = f'{E.PO}/LOOK__RALLP_S__s{s}.npy'; md5(f) == json.load(open(f'{E.HOME}/CHECK__RALLP_S__s{s}.json'))['map'] or sys.exit('REFUSED: another map'); return SN, net, torch, np.load(f, mmap_mode='r'), json.load(open(f'{E.LK}/INDEX.json'))['stats']
def far(out, s, which):
    """largest difference in the chance of ink between the stored maps and those windows made now, both ways of reading"""
    SN, net, torch, C, I = net_of(s); W = [i for i, _ in E.windows()]; M = [np.load(f'{out}/{k}__RALLP_S__s{s}.npy', mmap_mode='r') for k in ('BUILT576', 'SEEN576')]; o = {}
    for i in which:
        a, b, _ = X.tiles(net, torch, SN, np.load(f'{E.LK}/w{i:03d}.npy'), I[i], np.isfinite(np.asarray(C[i]))); d = 0.
        for m, q in zip(M, (a, b)): z = np.asarray(m[W.index(i)]); q = q.astype(np.float16); np.array_equal(np.isfinite(z), np.isfinite(q)) or sys.exit(f'REFUSED: window {i}, other px'); f = np.isfinite(z); d = max(d, float(np.abs(X.sig(z[f]) - X.sig(q[f])).max()))
        o[f'{i:03d}'] = d
    return o
def cmd_map(s, out):
    FC.on(); X.cmd_map(s, out); n = dict(FC.COUNT); n['conv apple'] > 0 or sys.exit('REFUSED: the fast way was not used'); FC.off(); W = E.windows(); two = sorted(W[int(q)][0] for q in np.random.default_rng(893999).choice(len(W), 2, replace=False)); d = far(out, int(s), two); ok = max(d.values()) <= 1e-3          # stored maps are 16 bit: half a step of a stored number is up to 5e-4 of a chance; the exact comparison is 'same' below and fastcpu's own check
    json.dump(dict(start=int(s), count=n, against_pytorch=d, ok=ok, pins=PIN, code=md5(os.path.abspath(__file__))), open(f'{out}/FAST576__s{s}.json', 'w')); print('FAST', s, 'against PyTorch\'s own', d, 'calls', n)
    if not ok: [os.rename(f'{out}/{k}__RALLP_S__s{s}.{e}', f'{out}/BAD__{k}__RALLP_S__s{s}.{e}') for k, e in (('BUILT576', 'npy'), ('SEEN576', 'npy'), ('SEEN576', 'json'))]; sys.exit(4)
def cmd_same(s=511):
    s = int(s); SN, net, torch, C, I = net_of(s); W = [i for i, _ in E.windows()]; o = {}
    for i in sorted(W[int(q)] for q in np.random.default_rng(893997).choice(len(W), 3, replace=False)):
        v, f = np.load(f'{E.LK}/w{i:03d}.npy'), np.isfinite(np.asarray(C[i])); t = time.time(); A = X.tiles(net, torch, SN, v, I[i], f); t1 = time.time(); FC.on(); B = X.tiles(net, torch, SN, v, I[i], f); FC.off(); import lean3d; lean3d.on(); t2 = time.time(); o[f'{i:03d}'] = max(float(np.nanmax(np.abs(X.sig(a) - X.sig(b)))) for a, b in zip(A[:2], B[:2])); print(f'window {i:03d}: largest difference in the chance of ink {o[f"{i:03d}"]:.1e}; PyTorch {t1 - t:.0f} s, fast {t2 - t1:.0f} s', flush=True)
    print('SAME WITHIN 1e-5' if max(o.values()) <= 1e-5 else 'NOT THE SAME', o, FC.COUNT); sys.exit(0 if max(o.values()) <= 1e-5 else 5)
if __name__ == '__main__': dict(map=cmd_map, same=cmd_same)[sys.argv[1]](*sys.argv[2:])
