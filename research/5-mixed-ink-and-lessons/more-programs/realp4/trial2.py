"""trial2.py N SECONDS: real files of N listed windows, half from 1 July pieces, saved in trial/c as they come (go on where it stopped), then packed by p4pack.one() from the saved files."""
import sys, os, json, time, hashlib, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import p4pack as P; from concurrent.futures import ThreadPoolExecutor
N, T = int(sys.argv[1]), float(sys.argv[2]); t0 = time.time(); os.makedirs('trial/c', exist_ok=True); L = json.load(open('out/LIST_REAL2.json')); jl = [w for w in L['windows'] if L['pieces'][w['p']]['seg'][:8] == '20260701']; ju = [w for w in L['windows'] if L['pieces'][w['p']]['seg'][:8] == '20260623']; W = [q for a in zip(jl, ju) for q in a][:N]; os.environ['WEB_TIMEOUT'] = '60'; n = [0]
class Late(Exception): pass
def get(k, a, b):
    f = 'trial/c/' + hashlib.md5(f'{k}|{a}|{b}'.encode()).hexdigest()
    if os.path.exists(f): d = open(f, 'rb').read(); return d or None
    if time.time() - t0 > T: raise Late
    d = P.web(k, a, b, 2); open(f + '.t', 'wb').write(d or b''); os.replace(f + '.t', f); n[0] += len(d or b''); return d
Z = np.load('out/MASKS_REAL2.npz'); L['windows'] = W; P._J.update(L=L, mask={k: np.unpackbits(Z[k], axis=-1).astype(bool) for k in Z.files if any(L['pieces'][w['p']]['seg'] in k for w in W)}); P._J.update(svt=np.zeros((N, 1024, 1024, 17), np.uint8), t=np.zeros((N, 1024, 1024), np.uint8), pap=np.zeros((N, 1024, 128), np.uint8))
with ThreadPoolExecutor(int(os.environ.get('C', '6'))) as ex:
    for i, w in enumerate(W):
        if os.path.exists(f'trial/r{i}.json'): continue
        try: t = time.time(); r = P.one(i, w, ex, get); r['sec'] = round(time.time() - t, 1)
        except Late: print('time is up at window', i); break
        except Exception as e: print('window', i, repr(e)[:150]); break
        json.dump(r, open(f'trial/r{i}.json', 'w')); np.savez_compressed(f'trial/w{i}.npz', v=P._J['svt'][i], t=P._J['t'][i], p=P._J['pap'][i]); print(i, L['pieces'][w['p']]['seg'], {k: r.get(k) for k in ('why', 'free', 'ink', 'papyrus', 'missing', 'marks', 'look_st', 'sec')}, flush=True)
print(f'{n[0] / 1e6:.1f} MB in {time.time() - t0:.0f} s; saved files', len([f for f in os.listdir('trial/c')]))
