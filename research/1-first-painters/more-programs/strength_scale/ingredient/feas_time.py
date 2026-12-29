"""lab ingredient label-free feasibility (PF0 step): time and memory of the shared-normalisation (mode W) path on ONE 1B
own-training 0814 window, with a SYNTHETIC disk 'letter' on bare papyrus. No labelled letter is read or scored; nothing is
saved except times and the peak footprint. Uses my md5-checked copies of lab bench's fixin.py / yard_cause.py.
"""
import json, os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor')
import numpy as np
import yard_cause as YC          # vendor copy 7cf7de09 (imports the painter lab's frozen modules read-only, -B)
FI, W, AS, A, T3 = YC.FI, YC.W, YC.AS, YC.A, YC.T3
G33 = YC.G33
T = 'LABS/first_painters/data/teach'; PACK = 'LABS/first_painters/data/cgen5/pack'
SPLIT = 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'
assert A.md5f(f'{HERE}/vendor/fixin.py') == '72b3efeb156c2e4d2625e540e5568f55' and A.md5f(f'{HERE}/vendor/yard_cause.py') == '7cf7de0986bf7f873d6863bbbad3904e'
def foot():
    o = subprocess.run(['vmmap', '--summary', str(os.getpid())], capture_output=True, text=True).stdout
    return next((l.split(':', 1)[1].strip() for l in o.splitlines() if 'Physical footprint (peak)' in l), '?')
def main(out):
    import torch, cv2; torch.set_num_threads(2); cv2.setNumThreads(1)
    cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision()
    Z = json.load(open(f'{T}/RP_SEAL.json')); nm = 'T3__RP__1B__s131'; h = Z['weights'][nm]
    assert A.md5f(f'{T}/rp_set/{nm}.pt') == h, 'not the sealed weight'
    sp = json.load(open(SPLIT)); tr = sp['cells']['1B']['train']
    J = json.load(open(f'{PACK}/MANIFEST_V5.json')); smp = {q['win']: q['sample'] for q in J['windows'] if q['fold'] == 1}
    win = sorted(w for w in tr if smp.get(w) == 'PHerc0814')[0]          # first 1B own-training 0814 window (as lab bench's proofs)
    D = A.Data(PACK, 1, names=[win]); assert D.names == [win]
    t0 = time.time(); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{T}/rp_set/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
    V = np.asarray(D.V(win)); st = px.norm_stats(D, [win], {})[0]; Tm = D.T(win); Pp = D.P(win); blank = px.allow_of(Tm, Pp); tl = {'load': time.time() - t0}
    t0 = time.time(); X5 = FI.prep(V, st); S = FI.stats(m, X5); tl['stats'] = time.time() - t0
    t0 = time.time(); G = FI.stem_map(m, X5, S); tl['stem_window'] = time.time() - t0; del X5
    t0 = time.time(); sb = np.sort(px.smooth(FI.body_tiled(m, G))[blank]); tl['reference_window'] = time.time() - t0
    # synthetic 'letter': a disk of radius 22 px in the middle of a 160 tile whose K + 8 is all blank (bare, unlabelled papyrus)
    rng = np.random.default_rng(1); yy, xx = np.mgrid[:160, :160]; K = (yy - 80) ** 2 + (xx - 80) ** 2 <= 22 ** 2; Km = AS.sdist(K) <= AS.MPX
    ok = []
    for _ in range(4000):
        y, x = rng.integers(64, 1024 - 224, 2)
        if blank[y:y + 160, x:x + 160][Km].all(): ok.append((int(y), int(x)))
        if len(ok) == 2: break
    assert len(ok) == 2, 'no two bare tiles'
    (y, x), (dy, dx) = ok; own = np.array(V[:, y:y + 160, x:x + 160], np.float32); don = np.array(V[:, dy:dy + 160, dx:dx + 160], np.float32)
    sd = AS.sdist(K).astype(np.float32); q = np.ones(17)
    vers = {}
    for part in G33.PARTS: vers['rm ' + part] = G33.swap(own, np.where(Km, don, own), part, Km, sd, q); vers['gr ' + part] = G33.swap(np.where(Km, don, own), own, part, Km, sd, q)
    for k in range(8): vers[f'twin{k}'] = np.where(Km, own + rng.normal(0, 2, own.shape).astype(np.float32), own)
    def ed(v):
        ii, jj = np.nonzero(Km); return y + ii, x + jj, np.clip(np.rint(v[:, ii, jj]), 0, 255).astype(V.dtype)
    t0 = time.time(); sc = {k: YC.score_W(px, m, V, st, S, G, sb, K, (y, x), ed(v)) for k, v in vers.items()}; tl['per_version_W'] = (time.time() - t0) / len(vers)
    t0 = time.time(); cr = YC.score_C(px, m, V, st, sb, K, (y, x), ed(vers['rm core of the stroke'])); tl['one_version_C_crop'] = time.time() - t0
    o = dict(window=win, reader=nm, weight_md5=h, versions=len(vers), times_s={k: round(v, 3) for k, v in tl.items()}, peak=foot(), note='synthetic disk on bare papyrus; scores not saved')
    json.dump(o, open(out, 'w'), indent=1); print(json.dumps(o))
if __name__ == '__main__': main(sys.argv[1])
