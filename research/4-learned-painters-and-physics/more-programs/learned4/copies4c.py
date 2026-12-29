""""""
import sys; mode = sys.argv[1]; av = sys.argv[1:]; sys.argv = ['x']; H3 = 'LABS/learned4'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, 'LABS/learned3/code'); from base import *; import time
from scipy import fft as sf
ARMS = ['real', 'near', 'far1', 'far2', 'ink', 'twin', 'diff']; c = slice(16, 112); QN = 100; OUT = f'{H3}/out/FILL_%s.npz'; PF = f'{H3}/big/G4PC_B_0_0.npz'
def order(S):
    """half 0's letters from number 281 of lab match's order on (201-280 are the test page's)"""
    Z = np.load(f'{C2.OUT}/FM_B.npz'); st = dict(zip(Z['win'].astype(str), Z['st'])); J = np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[280:]; J = [int(i) for i in J if S.fit[i]][:80]; assert len(J) == 80; return J, st
def st_all(S, st): return [i for i in range(S.n) if S.win[i] in st]
def six(S, i, Z, pos):
    """7 arms; diff = the untouched near spot plus (ink fill minus bare fill): no rebuilt papyrus in it (the repair lab history named, 04:11)"""
    X = S.x(i)[:, :, c, c].astype(np.float32); a, b = (Z[k][pos[i]].astype(np.float32) for k in ('ink', 'bare')); return np.concatenate([X, a[None], b[None], np.clip(X[1] + a - b, 1, 255)[None]]).astype(np.float32)
def painted(): Z = dict(np.load(PF)); return Z, {int(i): k for k, i in enumerate(Z['idx'])}
FL = lambda a: a[:, 8:13] - np.stack([np.stack([cv2.GaussianBlur(l, (0, 0), 2.) for l in q]) for q in a[:, 8:13]])
class Search:
    """closest teaching letter to a patch: correlation of the fine pattern, layers 8-12, over the stroke's px, shifts up to 8 px, 4 flips"""
    def __init__(s, S, T): f = FL(np.stack([S.x(i)[0] for i in T]).astype(np.float32)); s.F = sf.rfft2(f, s=(160, 160)).astype(np.complex64); s.E = sf.rfft2((f * f).sum(1), s=(160, 160)).astype(np.complex64)
    def __call__(s, p, m):
        """p (17, 96, 96), m (96, 96) stroke -> best correlation, which letter"""
        t = FL(p[None])[0]; t = (t - t[:, m].mean(1)[:, None, None]) * m; b = (-1., -1)
        for a in range(4):
            q, k = (t[:, ::-1] if a & 1 else t), (m[::-1] if a & 1 else m); q, k = (q[:, :, ::-1] if a & 2 else q), (k[:, ::-1] if a & 2 else k); n = sf.irfft2((s.F * np.conj(sf.rfft2(q, s=(160, 160)))).sum(1), s=(160, 160))[:, 8:25, 8:25]; e = sf.irfft2(s.E * np.conj(sf.rfft2(k.astype(np.float32), s=(160, 160))), s=(160, 160))[:, 8:25, 8:25]; r = (n / np.sqrt(np.maximum(e, 1e-3) * (t * t).sum())).reshape(len(n), -1).max(1); j = int(r.argmax()); b = max(b, (float(r[j]), j))
        return b
def copies():
    S = Side('B'); T = np.flatnonzero(~S.fit); Q = Search(S, T); J, _ = order(S); Z, pos = painted(); t0 = time.time(); g = np.random.default_rng(920900); M = {i: core(S.sd[i])[c, c] for i in J}; near = [Q(S.x(i)[1][:, c, c].astype(np.float32), M[i]) for i in J]; far = [Q(S.x(i)[2][:, c, c].astype(np.float32), M[i]) for i in J]; line = float(np.quantile([v[0] for v in near + far], .99)); D = g.choice(len(T), 40, False); con = []
    for i, d in zip(J[:40], D): p = S.x(i)[1][:, c, c].astype(np.float32); q = S.x(T[d])[0][:, c, c].astype(np.float32); k = S.sd[i][c, c] <= 6; p[:, k] = q[:, k]; v = Q(p, M[i]); con.append(v[0] > line and v[1] == d)
    r = {a: [Q(Z[a][pos[i]].astype(np.float32), M[i]) for i in J] for a in ('ink', 'bare')}; sh = {a: np.mean([v[0] > line for v in q]) for a, q in r.items()}; ok = np.mean(con) >= .9; print(f'line {line:.3f} (highest 1 % of 160 bare spots) | control, pasted teaching letters found {np.mean(con):.2f} (bar .90) | painted ink above the line {sh["ink"]:.2f}, twin {sh["bare"]:.2f} | middle: bare {np.median([v[0] for v in near]):.3f}, ink {np.median([v[0] for v in r["ink"]]):.3f} |', 'NO WORD' if not ok else 'STORED' if sh['ink'] > .1 else 'NOT STORED', f'| {time.time() - t0:.0f} s')
def run(seed, model=None, Zp=None):
    import torch; sys.path.insert(0, 'LABS/learned/code'); torch.set_num_threads(1); t0 = time.time()
    if model: m, px = model, None
    else: import proof as P; m, px = P.reader(seed)
    S = Side('B'); J, st = order(S); J = J[:3] if model else J; Z, pos = Zp or painted(); R = []; qs = np.linspace(.005, .995, QN)
    for i in J:
        V = six(S, i, Z, pos); a, b = st[S.win[i]]; K = ((S.sd[i] <= 0) & BOX)[c, c]; o = []
        with torch.no_grad():
            for j in range(0, len(V), 2): p = torch.sigmoid(m((torch.from_numpy(V[j:j + 2]) - float(a)) / float(b))).numpy(); o += [(u if model else px.smooth(u)).astype(np.float32) for u in p]
        R.append([np.quantile(p[K], qs) for p in o])
    if model: return np.array(R)
    np.savez(OUT % seed, r=np.array(R, np.float32), idx=J, place=S.place[J]); print(seed, len(J), f'{time.time() - t0:.0f} s')
def rank(r, pool): return (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool)
def report(E, pl):
    from read_clear import Boot
    B = Boot(pl); e = E.mean(0); f = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; real = e[:, 0] - e[:, 1]; r0 = B(real); t = e[:, 5] - e[:, 1]; v = e[:, 4] - e[:, 5]; s = (B.W @ v) / (B.W @ real); m = v.mean() / real.mean(); lo, hi = np.quantile(s, (.025, .975)); ok = r0[1] > 0 and -.25 * r0[0] < B(t)[1] and B(t)[2] < .25 * r0[0]; w = 'NO WORD (control)' if not ok else 'SEEN' if m >= .5 and lo > .25 else 'NOT SEEN' if hi < .25 else 'UNCLEAR'; print('letters', len(pl), 'places', len(set(pl)), '| real - near', f(real), '| twin - near', f(t), '| ink - twin', f(v), f'| share of real {m:.2f} [{lo:.2f}, {hi:.2f}] | {w}'); dv = e[:, 6] - e[:, 1]; ds = (B.W @ dv) / (B.W @ real); print('SECOND ARM, untouched papyrus + (ink fill - bare fill), minus near:', f(dv), f'| share of real {dv.mean() / real.mean():.2f} [{np.quantile(ds, .025):.2f}, {np.quantile(ds, .975):.2f}] | decides nothing'); print('per reader, ink - twin:', [round(float((q[:, 4] - q[:, 5]).mean()), 3) for q in E]); return w
def rim(S, J, Z, pos):
    """the checker 03:27: brightness step across the border of the filled region (4 to 6 px outside the stroke minus 6 to 8 px), layers 3-13, ink fill, bare fill and the untouched spot"""
    r = {k: [] for k in ('ink fill', 'bare fill', 'untouched')}
    for i in J:
        d = S.sd[i][c, c]; a, b = (d > 4) & (d <= 6), (d > 6) & (d <= 8)
        for k, x in zip(r, (Z['ink'][pos[i]], Z['bare'][pos[i]], S.x(i)[1][:, c, c])): x = x[3:14].astype(np.float32); r[k].append(x[:, a].mean(1) - x[:, b].mean(1))
    for k, v in r.items(): v = np.array(v); print(f'  step at the border of the filled region, {k}: mean {v.mean():+.2f} grey, size {np.abs(v.mean(1)).mean():.2f}')
def read():
    import glob; print('lab seen round 3 files present before this read:', len(glob.glob('LABS/seen/out/H3_*'))); S = Side('B'); J, st = order(S); print('side B clear letters', S.n, '| read by or kept for others before this', 280, '| this read', len(J), '| still unread after it', len(st_all(S, st)) - 280 - len(J)); rim(S, J, *painted())
    E = []
    for s in (511, 512, 513): os.path.exists(OUT % s) or sys.exit(f'reader {s} missing'); z = np.load(OUT % s); len(z['r']) == 80 or sys.exit('not 80 letters'); E.append(rank(z['r'], np.sort(z['r'][:, 1:4].ravel())))
    report(np.array(E), z['place'])
def test():
    S = Side('B'); J, st = order(S); used = np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[:280]; ok = [not set(J) & set(map(int, used)), all(S.fit[J])]; print('PASS' if all(ok) else 'FAIL', f'80 letters, none of the first 280 (read by, or kept for, others), all in the painted half, {len(set(S.place[J]))} places'); T = np.flatnonzero(~S.fit); Q = Search(S, T[:30]); p = S.x(J[0])[1][:, c, c].astype(np.float32); m = core(S.sd[J[0]])[c, c]; a = Q(p, m); q = S.x(T[7])[0].astype(np.float32)[:, 12:108, 19:115][:, ::-1]; b = Q(np.ascontiguousarray(q), m); print('PASS' if b[1] == 7 and b[0] > .95 > a[0] else 'FAIL', f'a moved and flipped teaching letter is found: {b[0]:.2f} (letter {b[1]}); a bare spot gives {a[0]:.2f}')
    Zp = (dict(ink=np.stack([S.x(i)[0][:, c, c] for i in J[:3]]), bare=np.stack([S.x(i)[2][:, c, c] for i in J[:3]])), {i: k for k, i in enumerate(J[:3])}); r = run(0, lambda x: x[:, 9], Zp); print('PASS' if r.shape == (3, 7, QN) and np.allclose(r[:, 4], r[:, 0]) else 'FAIL', 'stand-in reader runs, arms in the right order'); g = np.random.default_rng(1); pl = g.integers(0, 40, 80).astype(str); o = []
    for ink, tw in ((.4, 0), (.05, 0), (.4, .25), (.0, -.25)): X = g.normal(.5, .05, (3, 80, 7)); X[:, :, 0] += .45; X[:, :, 4] += ink; X[:, :, 5] += tw; X[:, :, 6] += ink - tw; o.append(report(X, pl))
    rim(S, J[:3], *Zp); print('PASS' if o == ['SEEN', 'NOT SEEN', 'NO WORD (control)', 'NO WORD (control)'] else 'FAIL', 'planted answers come back', o)
if __name__ == '__main__': dict(copies=copies, run=lambda: run(int(av[1])), read=read, test=test)[mode]()
