"""
argus3 as the painter lab's a3k0.py loads it, convolutions by lab firstink's lean3d.py 36b05867; each 128 px crop lies in its own untouched 256 px surroundings, the map is moved back 8 px (lab seen's argus.py). Every piece also reads 'near' and 'own', which lab seen stored: they must come back within .001."""
import sys, os; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); from score1 import *; import json as js
AR = ['near', 'far1', 'far2', 'own', 'own_t'] + [a + t for a in ('p8', 'p16', 'p32', 'p64', 'am', 'd30', 'd300', 'v300', 'lv', 'all') for t in ('', '_t')]; LF = 'LABS/firstink/code'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); hm = lambda a: dict(far1=2, far2=3).get(a, 1)
def net():
    import torch; sys.path[:0] = ['LABS/first_painters/code', LF]; assert md5f(f'{LF}/lean3d.py') == '36b05867ad54726ea1ccb730df5aa625'; import a3k0, lean3d; a3k0.load('cpu', 1); lean3d.on(); return a3k0, torch
def go(pc, dry=False):
    f = f'{ME}/out/A1_{pc}.npz'
    if not dry:
        t = open(f'{ME}/LOCK_A1.txt').read(); assert 'the checker' in t and 'PASS' in t and all(md5f(f'{ME}/code/{x}') in t for x in ('argus1.py', 'score1.py', 'build.py')), 'REFUSED: no PASS on file'
        if os.path.exists(f): return
    import resource; t0 = time.time(); S, J = letters(); T = tables(S, J); lib = Lib(S, J); A3, torch = net(); I = J[:50][2 * pc:2 * pc + 2][:1 if dry else 2]; kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; R = []; g = np.random.default_rng(5)
    for i in I:
        O, k, _ = arms_r1(S, lib, i, T[bool(S.tune[i])]); v = sv(st[S.win[i]][1]); X = S.x(i); H, W = v.shape[1:]; P = []; o = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); P.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(P[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], X[e]), 'place'
        for a in AR[:3] if dry else AR:
            c0, y, x = P[hm(a)]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = np.moveaxis(O[a], -1, 0); c0 = g.normal(100, 30, c0.shape).astype(np.float32) if dry else c0
            with torch.no_grad(): u = torch.sigmoid(A3.fwd(torch.from_numpy(A3.norm(c0))[None, None]).float()).numpy().reshape(256, 256)
            m = np.zeros_like(u); m[8:, 8:] = u[:-8, :-8]; m = cv2.GaussianBlur(m, (0, 0), 1.5); o.append(np.quantile(m[y:y + 128, x:x + 128][k], QS))
        R.append(o)
    R = np.array(R, np.float32); info = f'piece {pc}, {len(I)} letters, {R.shape[1]} arms, {time.time() - t0:.0f} s, processor {time.process_time():.0f} s, peak GB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f}'
    if dry: print('dry, noise only:', info); return
    Z = np.load('LABS/seen/out/ARGUS_R1.npz'); n = [str(x) for x in Z['names']]; row = [list(Z['idx']).index(i) for i in I]; gap = max(float(abs(R[:, AR.index(a)] - Z['r'][row][:, n.index(a)]).max()) for a in ('near', 'far1', 'own', 'own_t')); assert gap < .001, f'lab seen\'s stored answers do not come back: {gap}'
    np.savez(f + '.tmp.npz', r=R, names=np.array(AR), idx=I, place=S.place[I], gap=gap); os.replace(f + '.tmp.npz', f); print(info, 'largest gap to the stored answers', round(gap, 6), flush=True)
def read3():
    f = [f'{ME}/out/A1_{p}.npz' for p in range(25)]; all(map(os.path.exists, f)) or sys.exit('pieces missing'); z = [np.load(x) for x in f]; print('ARGUS3, 50 letters. It learned from Paris 4: its yardstick is an upper bound. Largest gap to stored answers', max(float(q['gap']) for q in z)); words(np.concatenate([q['r'] for q in z])[None], AR, np.concatenate([q['place'] for q in z]))
if __name__ == '__main__': read3() if sys.argv[1] == 'read' else go(0, True) if sys.argv[1] == 'dry' else go(int(sys.argv[2]))
