"""lab ink0211 seen139a.py (the test page): seen139.py's crops and score with argus3 as the reader. seen139a.py run DEV | read | dry DEV (places and shapes checked; argus3 reads noise only, no score printed)"""
import os, sys, time; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src')
sys.path.insert(0, 'LABS/ink0211/code'); import seen139 as E, numpy as np
S = E.S; H = E.H; LOCK = f'{H}/LOCK_SEEN_A.txt'; NEW = ('PLACE', 'PLACE', 'PLACE'); HOME = [0, 1, 2, 3] + [1] * 12 + [0] + [1] * 3; assert len(HOME) == len(E.ARMS) and E.ARMS[16] == 'hole'
def run(dev, dry=False):
    dry = dry is True
    if not dry: t = open(LOCK).read(); assert '[the judge]' in t and '[the checker]' in t and S.md5f(os.path.abspath(__file__)) in t, 'REFUSED: no line on file'
    M, J, W, pl = E.letters(); R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{S.F}/data/cgen5/pack', 0); import mklook; half = mklook.halves()[0]; A = np.load(f'{E.B}/F_clearS.npy', mmap_mode='r'); sys.path.insert(0, f'{S.F}/code'); import a3k0; t0 = time.time(); g = np.random.default_rng(5)
    def one(i):
        V = D.V(W[i]); T = []
        for k in range(4):
            y, x = (int(v) - 64 for v in M['yx'][i, k]); assert 0 <= min(y, x) and max(y, x) <= 896; ya, xa = (int(np.clip(v - 64, 0, 768)) for v in (y, x)); T.append((np.array(V[:, ya:ya + 256, xa:xa + 256], np.float32), y - ya, x - xa)); assert (T[k][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128] == A[i, k]).all(), 'place'
        X = E.crops(np.asarray(A[i]), M['sd'][i], i, 'Y' if half[W[i].split('_')[2]] == 'X' else 'X'); K = (M['sd'][i] <= 0) & E.BOX & ~M['bad'][i].astype(bool); Z = []
        for v, h in zip(X, HOME): c, y, x = T[h]; c = c.copy(); c[:, y:y + 128, x:x + 128] = v; Z.append(a3k0.norm(g.normal(100, 30, c.shape).astype(np.float32) if dry else c))
        o = []
        with torch.no_grad():
            for j in range(0, len(Z), 4): u = torch.sigmoid(a3k0.fwd(torch.from_numpy(np.stack(Z[j:j + 4]))[:, None].to(a3k0.dev)).float()).cpu().numpy().reshape(-1, 256, 256); o += list(u)
        q = []
        for u, h in zip(o, HOME): _, y, x = T[h]; b = np.zeros_like(u); b[8:, 8:] = u[:-8, :-8]; q.append(np.quantile(px.smooth(b[y:y + 128, x:x + 128])[K], E.qs))
        return q
    a3k0.load(dev, 1); R = np.array([one(i) for i in (J[::40] if dry else J)], np.float32)
    if not dry and dev != 'cpu': a3k0.load('cpu', 1); d = float(np.abs(np.array([one(i) for i in J[::40]], np.float32) - R[::40]).max()); print('CPU repeat of 3 letters, largest difference', round(d, 5), flush=True); assert d < .01, 'GPU and CPU disagree: nothing saved'
    print('letters', len(R), 'finite', bool(np.isfinite(R).all()), f'{time.time() - t0:.0f} s, peak GB', round(E.resource.getrusage(E.resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
    if dry: print('dry: every crop lies at its stored place; argus3 read noise only'); return
    np.savez(f'{H}/out/SEEN139_argus3.npz', r=R, idx=J, place=pl[J], seg=np.array([W[i].split('_')[2] for i in J]))
def word(r, pl, sg):
    """does it see the look at all? look minus near, against a quarter of real minus near"""
    pool = np.sort(r[:, 1:4].ravel()); e = ((np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')) / 2 / len(pool)).mean(-1); g = np.random.default_rng(930811); WT = []
    for u in (pl, sg): k, ix = np.unique(u, return_inverse=True); WT.append(np.array([np.bincount(g.integers(0, len(k), len(k)), minlength=len(k))[ix] for _ in range(2000)], float))
    re = (e[:, 0] - e[:, 1]).mean(); o = {}
    for n in ('look139', 'look139x3', 'lookP4'): v = e[:, E.ARMS.index(n)] - e[:, 1]; lo, hi = min(np.quantile(w @ v / w.sum(1), .025) for w in WT), max(np.quantile(w @ v / w.sum(1), .975) for w in WT); o[n] = 'SEES IT' if lo > 0 else "DOESN'T SEE IT" if hi < .25 * re else 'UNCLEAR'; print(f'  {n:10s} minus near {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {o[n]} (against the near spot; no twin)')
    k = np.isin(sg, NEW); d = e[k, 0] - e[k, 1]; print(f'  pieces argus3 never trained on: {k.sum()} letters, real - near {d.mean():+.3f} (no word); the other {(~k).sum()}: {(e[~k, 0] - e[~k, 1]).mean():+.3f}'); return o
def read(): z = np.load(f'{H}/out/SEEN139_argus3.npz'); print('argus3, trained on 9 of these 12 pieces: real is an upper bound'); c = E.report([z['r']], z['place'], z['seg']); o = word(z['r'], z['place'], z['seg']); print('  (without passing controls these words are void)' if 'NO WORD' in c.values() else '')
if __name__ == '__main__': {'run': run, 'read': read, 'dry': lambda d: run(d, True)}[sys.argv[1]](*sys.argv[2:])
