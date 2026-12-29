"""
Way of lab seen's argus.py 957db112: every 128 px crop lies in its own untouched 256 px surroundings, argus3 through the painter lab's a3k0.py, map moved back 8 px, blurred 1.5 px, same score as the small readers. On the processor with fastcpu 6213c65a."""
import sys, os; AW = sys.argv[1:]; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); sys.argv = ['see3', 'none']
exec(open('LABS/endless/code/see3.py').read().split("\nif __name__ ==")[0]); import json as js
MAPS = ['near', 'far1', 'far2', 'own', 'own_t', 'c24', 'c24_t', 'n24', 'n24_t']


def run4(part, dry=False):
    import torch, resource; torch.set_num_threads(1); sys.path[:0] = ['LABS/speed/check1', 'LABS/first_painters/code']; import fastcpu, a3k0; m5 = lambda f: _h.md5(open(f, 'rb').read()).hexdigest(); assert m5(fastcpu.__file__) == '6213c65aa7f6f2dc736f7f442eea0729' and m5(a3k0.__file__) == '333a2254d191213c7571f52c40050e67'
    t0 = time.process_time(); a3k0.load('cpu', 1); fastcpu.on(); S = side(); M = J2.Maker(); kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; J = S.J[:1] if dry else S.J[PER * part:PER * part + PER]; r = np.full((1, len(J), len(N3), 100), np.nan, np.float32); lg = np.full((1, len(J), len(N3)), np.nan, np.float32); I = []; tm = 0
    for q, i in enumerate(J):
        V, K, Kn, info = crops3(M, S, i); I.append(info); v = sv(st[S.win[i]][1]); H, W = v.shape[1:]; A = S.x(i); T = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); T.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(T[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], A[e]), 'place'
        for n in MAPS[:1] if dry else MAPS:
            c0, y, x = T[dict(far1=2, far2=3).get(n, 1)]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = V[N3.index(n)]; t = time.process_time()
            with torch.no_grad(): z = a3k0.fwd(torch.from_numpy(a3k0.norm(c0)[None])[:, None]).float().numpy().reshape(256, 256)
            tm += time.process_time() - t; f = lambda a: cv2.GaussianBlur(np.pad(a[:-8, :-8], ((8, 0), (8, 0)), mode='edge'), (0, 0), 1.5)[y:y + 128, x:x + 128]; p, z = f((1 / (1 + np.exp(-z))).astype(np.float32)), f(z)
            for nm, k in ((n, Kn if n.startswith('n24') else K), *(((n + '_n', Kn),) if n in MAPS[:3] else ())): r[0, q, N3.index(nm)] = np.quantile(p[k], QS); lg[0, q, N3.index(nm)] = z[k].mean()
    pk = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)
    if dry: print('DRY: places right, map finite', np.isfinite(r[0, 0, 0]).all(), f'| {tm:.1f} core s a map, start {time.process_time() - t0 - tm:.0f} s | peak GB', pk, fastcpu.COUNT); return
    c = [m5(f'{HR}/code/{f}.py') for f in ('join2', 'see3', 'argus3join')]; np.savez(f'{HR}/out/tmp_A3_{part}.npz', r=r, logit=lg, idx=J, place=S.place[J], info=np.array(I, float), code=np.array(c)); os.replace(f'{HR}/out/tmp_A3_{part}.npz', f'{HR}/out/A3_{part}.npz'); print('part', part, len(J), 'letters', f'{time.process_time() - t0:.0f} core s, peak GB', pk, flush=True)


def read4():
    global ARM3
    z = [np.load(f'{HR}/out/A3_{p}.npz') for p in range(PARTS_)]; assert len({tuple(q['code']) for q in z}) == 1; r, lg = (np.concatenate([q[k] for q in z], 1) for k in ('r', 'logit')); ARM3 = ('c24', 'n24'); print('ARGUS3; it had Paris 4 in its training mix. Letters', r.shape[1]); r, lg = np.nan_to_num(r), np.nan_to_num(lg); read3((r, lg, np.concatenate([q['place'] for q in z])))


if __name__ == '__main__': run4(0, True) if AW[0] == 'dry' else read4() if AW[0] == 'read' else run4(int(AW[1]))
