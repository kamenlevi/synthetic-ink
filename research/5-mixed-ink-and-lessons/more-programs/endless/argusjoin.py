"""
Way of lab seen's argus.py 957db112: every 128 px crop lies in its own untouched 256 px surroundings, argus3 through the painter lab's a3k0.py, map moved back 8 px, blurred 1.5 px, same score. On the processor with fastcpu 6213c65a, one crop at a time."""
import sys, os; AV = sys.argv[1:]; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); sys.argv = ['seejoin', 'none']
exec(open('LABS/endless/code/seejoin.py').read().split("\nif __name__ ==")[0]); import json as js
USE = ['near', 'far1', 'far2', 'own', 'own_t', 'big', 'big_t', 'new', 'new_t', 'mid', 'mid_t']; PERA = 4; PA = 10


def run2(part):
    import torch, resource; torch.set_num_threads(1); sys.path[:0] = ['LABS/speed/check1', 'LABS/first_painters/code']; import fastcpu, a3k0; assert hashlib.md5(open(fastcpu.__file__, 'rb').read()).hexdigest() == '6213c65aa7f6f2dc736f7f442eea0729'; t0 = time.process_time(); a3k0.load('cpu', 1); fastcpu.on(); S = side(); M = Jn.Maker(); kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; J = S.J[PERA * part:PERA * part + PERA]; R = []
    for i in J:
        V, K, Kn, _ = crops1(M, S, i); v = sv(st[S.win[i]][1]); H, W = v.shape[1:]; A = S.x(i); T = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); T.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(T[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], A[e]), 'place'
        o = []
        for n in USE:
            c0, y, x = T[dict(far1=2, far2=3).get(n, 1)]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = V[NAMES.index(n)]
            with torch.no_grad(): p = torch.sigmoid(a3k0.fwd(torch.from_numpy(a3k0.norm(c0)[None])[:, None]).float()).numpy().reshape(256, 256)
            m = np.zeros_like(p); m[8:, 8:] = p[:-8, :-8]; m = cv2.GaussianBlur(m, (0, 0), 1.5)[y:y + 128, x:x + 128]; o.append(np.quantile(m[Kn if n.startswith('new') else K], QS))
        R.append(o)
    np.savez(f'{HR}/out/tmp_A1_{part}.npz', names=np.array(USE), r=np.array(R, np.float32), idx=J, place=S.place[J], code=hashlib.md5(open(f'{HR}/code/join.py', 'rb').read()).hexdigest()); os.replace(f'{HR}/out/tmp_A1_{part}.npz', f'{HR}/out/A1_{part}.npz'); print('part', part, f'{time.process_time() - t0:.0f} core s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), fastcpu.COUNT, flush=True)


def read2():
    global ARMS, NAMES
    z = [np.load(f'{HR}/out/A1_{p}.npz') for p in range(PA)]; assert len({str(q['code']) for q in z}) == 1; ARMS, NAMES = ('own', 'big', 'new', 'mid'), USE; print('ARGUS3. It had Paris 4 in its training mix.'); read1((np.concatenate([q['r'] for q in z])[None], np.concatenate([q['place'] for q in z])))


if __name__ == '__main__': read2() if AV[0] == 'read' else run2(int(AV[1]))
