"""lab ink0211 seamcheck.py (the test page). seamcheck.py test | run LABEL WEIGHTS.pt [DEV] | read LABEL ... ; run and read need LOCK_SEAM.txt with the judge's and the checker's lines and this md5"""
import os, sys, json, time; sys.path.insert(0, 'LABS/ink0211/code'); import r0211b as B, numpy as np, cv2; S, F, H = B.S, B.F, B.H; OW = f'{S.LB}/reader0211/OPEN_WINDOWS.json'; NS = 6
def lock(): t = open(f'{H}/LOCK_SEAM.txt').read(); assert '[the judge]' in t and '[the checker]' in t and S.md5f(os.path.abspath(__file__)) in t, 'REFUSED: no line on file'
def spots():
    """(window, crop corner, outline, untouched crop, crop with a bare patch); the same for every reader"""
    R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 1); w = json.load(open(OW))['windows']; w = list(w) if not isinstance(w, dict) else list(w); w = sorted(x if isinstance(x, str) else x['win'] for x in w); w = [x for x in w if '_0814_' in x]; C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']; assert not set(w) & (set(C['train']) | set(C['test'])), 'closed or trained'
    M = np.load(f'{B.B0}/FM_clearS.npz'); q = np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139'); KK = [M['sd'][i] <= 0 for i in q]; g = np.random.default_rng(930900); O = []
    bare = {x: px.allow_of(np.asarray(D.T(x)), np.asarray(D.P(x))) for x in w}                       # the painter lab's bare px: teacher at most 64 and 8 px away from anything above it, on papyrus
    def spot(x, sd):
        for _ in range(200):
            y, c = (int(v) for v in g.integers(0, 1024 - 128, 2)); b = bare[x][y:y + 128, c:c + 128]; r = (sd > 6) & (sd <= 16) & b
            if (b[sd <= 10]).mean() > .98 and r.sum() >= 300: return y, c, r
        return None
    for x in w:
        for _ in range(NS):
            K = KK[g.integers(len(KK))]; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); o = [v for v in w if v != x][g.integers(len(w) - 1)]; a, e = spot(x, sd), spot(o, sd)
            if a is None or e is None or not 250 <= K.sum() <= 8192: continue
            V = np.array(D.V(x)[:, a[0]:a[0] + 128, a[1]:a[1] + 128]); E = np.array(D.V(o)[:, e[0]:e[0] + 128, e[1]:e[1] + 128]); O.append((x, a[:2], K, V, B.move(V, K, E, K, e[2])))
    return R2, px, a2, torch, D, O
def edges(px, D, w):
    """fixed crops with bare px near the papyrus's edge and bare px far from it: (window, crop, near, far)"""
    g = np.random.default_rng(930902); O = []
    for x in w:
        P = np.asarray(D.P(x)) & (np.asarray(D.V(x)) > 0).all(0); d = cv2.distanceTransform(P.astype(np.uint8), cv2.DIST_L2, 5); b = px.allow_of(np.asarray(D.T(x)), np.asarray(D.P(x))) & P; near, far = b & (d > 3) & (d <= 20), b & (d > 40); n = 0
        for _ in range(300):
            y, c = (int(v) for v in g.integers(0, 1024 - 128, 2)); q = np.s_[y:y + 128, c:c + 128]
            if near[q].sum() >= 300 and far[q].sum() >= 300: O.append((x, np.array(D.V(x)[:, y:y + 128, c:c + 128]), near[q], far[q])); n += 1
            if n == 3: break
    return O
def score_edges(net, px, torch, D, E, dev='cpu'):
    r = []
    with torch.no_grad():
        for x, V, a, b in E: m, s = px.norm_stats(D, [x], {})[0]; u = px.smooth(torch.sigmoid(net(torch.from_numpy((V[None].astype(np.float32) - np.float32(m)) / np.float32(s)).float().to(dev))).float().cpu().numpy().reshape(128, 128)); r.append(auc(u[a], u[b]))
    return np.array(r)
def auc(a, b): b = np.sort(b); return float(((np.searchsorted(b, a, 'left') + np.searchsorted(b, a, 'right')) / 2 / len(b)).mean())
def score(net, px, torch, D, O, dev='cpu'):
    r = []
    with torch.no_grad():
        for x, _, K, V, P in O: m, s = px.norm_stats(D, [x], {})[0]; t = torch.from_numpy((np.stack([V, P]).astype(np.float32) - np.float32(m)) / np.float32(s)).float(); u = torch.sigmoid(net(t.to(dev))).float().cpu().numpy().reshape(2, 128, 128); u = [px.smooth(v) for v in u]; r.append(auc(u[1][K], u[0][K]))
    return np.array(r)
def word(R, W, nm, what='bare patch above untouched', give=True):
    """R (readers, spots); place = window's segment and quarter is not known here, so windows are redrawn, then segments; the wider range counts"""
    e = R.mean(0); g = np.random.default_rng(930901); T = []
    for u in (W, np.array([w.split('_')[2] for w in W])): k, ix = np.unique(u, return_inverse=True); T.append(np.array([np.bincount(g.integers(0, len(k), len(k)), minlength=len(k))[ix] for _ in range(4000)], float))
    lo, hi = min(np.quantile(t @ e / t.sum(1), .025) for t in T), max(np.quantile(t @ e / t.sum(1), .975) for t in T); z = ('SEAMS LOOK LIKE INK' if lo > .5 else 'SEAMS LOOK BARE' if hi < .5 else 'NOT SHOWN') if give else 'no word'; print(f'{nm:14s} {what} {e.mean():.3f} [{lo:.3f}, {hi:.3f}] | per start {R.mean(1).round(3).tolist()} | {len(e)} spots, {len(set(W))} windows | {z}'); return z
def run(label, f, dev='cpu'):
    lock(); R2, px, a2, torch, D, O = spots(); torch.set_num_threads(1); n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f, map_location='cpu')); n.to(dev).eval(); E = edges(px, D, sorted({o[0] for o in O})); np.savez(f'{H}/out/SEAM_{label}.npz', r=score(n, px, torch, D, O, dev), w=np.array([o[0] for o in O]), e=score_edges(n, px, torch, D, E, dev), we=np.array([o[0] for o in E]), weights=S.md5f(f)); print('done', label)
def read(*labels):
    lock()
    for a in sorted({l.rsplit('_', 1)[0] for l in labels}): z = [np.load(f'{H}/out/SEAM_{l}.npz') for l in labels if l.rsplit('_', 1)[0] == a]; assert all((q['w'] == z[0]['w']).all() for q in z); word(np.stack([q['r'] for q in z]), z[0]['w'], a); print('   beside, no word: ', end=''); word(np.stack([q['e'] for q in z]), z[0]['we'], a, 'near the papyrus edge above far from it', False)
def test():
    """stand-ins: one sees nothing of the patch (another blur of the untouched spot: noise only), one sees fine detail jumps at the seam, one sees moved patches directly"""
    t0 = time.time(); R2, px, a2, torch, D, O = spots(); print('spots', len(O), 'windows', len({o[0] for o in O}), 'segments', len({o[0].split('_')[2] for o in O}), f'{time.time() - t0:.0f} s'); W = np.array([o[0] for o in O]); g = np.random.default_rng(1); ed = lambda K: cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5)
    assert all((o[3][:, ed(o[2]) > 7] == o[4][:, ed(o[2]) > 7]).all() for o in O); print('patches stay inside 7 px of the outline'); z = lambda k, d: g.normal(d, 1, k)
    assert word(np.array([[auc(z(500, 0), z(500, 0)) for _ in O] for _ in range(3)]), W, 'blind') == 'NOT SHOWN'; assert word(np.array([[auc(z(500, .3), z(500, 0)) for _ in O] for _ in range(3)]), W, 'sees seams') == 'SEAMS LOOK LIKE INK'; assert word(np.array([[auc(z(500, -.3), z(500, 0)) for _ in O] for _ in range(3)]), W, 'seams = bare') == 'SEAMS LOOK BARE'
    n = px.build_net(a2.NETS['HS']).eval(); torch.set_num_threads(1); E = edges(px, D, sorted(set(W))); print('edge crops', len(E), 'windows', len({q[0] for q in E})); print('random weights run through:', bool(np.isfinite(score(n, px, torch, D, O[:2])).all() and np.isfinite(score_edges(n, px, torch, D, E[:2])).all())); print('TEST OK')
if __name__ == '__main__': {'test': test, 'run': run, 'read': read}[sys.argv[1]](*sys.argv[2:])
