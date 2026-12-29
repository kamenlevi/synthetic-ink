""""""
import os, sys, json, subprocess, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, rot33 as Q; from scipy import ndimage as ndi; k_ = [0]; D = sys.argv[1]
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
v = np.random.default_rng(0).random((17, 64, 64)); ok('turning and turning back changes nothing, all 8', all(np.array_equal(Q.back(Q.turn(v, k, f), k, f), v) for k, f in Q.ORI)); ok('the 8 orientations are all different', len({Q.turn(v, k, f).tobytes() for k, f in Q.ORI}) == 8)
def made(read, seed=0):
    r = np.random.default_rng(seed); S, g, b = [[] for _ in range(9)], [], []
    for w in range(12):
        a = cv2.GaussianBlur(r.standard_normal((256, 256)), (0, 0), 1.5); lab = np.zeros((256, 256), int)
        for j in range(9): y, x = 30 + 75 * (j // 3), 30 + 75 * (j % 3); lab[y:y + 40, x:x + 6] = j + 1
        a = a / a.std() + .8 * (lab > 0); m = Q.maps(read, a[None])
        for i, z in enumerate(m + [np.mean(m, 0)]): z = z[0]; s = np.sort(z[lab == 0]); S[i] += [np.searchsorted(s, z[lab == j + 1]).mean() / len(s) for j in range(9)]
        g += [w] * 9; b += [j % 3 for j in range(9)]
    return Q.summary(np.array([S]), np.array(g), np.array(b))[0]
good = made(lambda a: cv2.GaussianBlur(a[0], (0, 0), 2)[None]); bad = made(lambda a: ndi.uniform_filter(a, (0, 25, 1))); ok(f"a reader that treats all directions alike: swing {good['swing_mean']:.4f}, not large", good['swing_mean'] < 1e-6 and not good['large']); ok(f"a reader that only knows upright strokes: swing {bad['swing_mean']:.3f}, LARGE", bad['large'] and bad['per_orientation']['90'] < bad['per_orientation']['0'] - .03 and abs(bad['per_orientation']['180'] - bad['per_orientation']['0']) < .02)
import rot33, a3data as A, stem3, torch; cg5, px, a2, run = A.frozen(); stem3.add(px, a2); w = f'{D}/rotw'
for c in ('0A', '1B'):
    os.makedirs(f'{w}/a3-main-{c.lower()}/out/weights', exist_ok=True)
    for a in ('R', 'R25'):
        for s in (1, 2): torch.manual_seed(s); torch.save(px.build_net(a2.NETS['HS']).state_dict(), f'{w}/a3-main-{c.lower()}/out/weights/A3__{a}__{c}__s{s}.pt')
t0 = time.time(); q = subprocess.run([sys.executable, '-B', f'{H}/rot33.py', f'{D}/pack', f'{D}/SEL.json', w, f'{D}/ROT.json', '--dry', '--limit', '1', '--cells', '0A,1B', '--seeds', '1,2'], capture_output=True, text=True); print((q.stdout + q.stderr)[-1500:]); ok('end to end on made-up windows', q.returncode == 0 and set(json.load(open(f'{D}/ROT.json'))) >= {'R', 'R25'}); print(f'   {(time.time() - t0) / 64:.1f} s a window and orientation, CPU, 4 threads'); ok('refused: the GPU without a grant', subprocess.run([sys.executable, '-B', f'{H}/rot33.py', f'{D}/pack', f'{D}/SEL.json', w, f'{D}/R2.json', '--dry', '--device', 'mps'], capture_output=True).returncode != 0); print('ALL', k_[0], 'TESTS PASSED | rot33', A.md5f(f'{H}/rot33.py'))
