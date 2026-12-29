"""lab inkspec paintcheck.py: does a painter's stroke have what moved real ink has? Prints PASS / FAIL / TOO FEW / GAP line by line.

       paintcheck.py test HALF [ARM]        (lab inkspec's own arms: own, other must pass, all fakes must fail)
FILE.npz: host, ink, bare = uint8 (n, 17, 128, 128), whole grey levels 0..255, layers in the stored order: the same papyrus untouched, painted with ink, and painted by the SAME call without ink (the bare twin);
          sd = float (n, 128, 128), distance in px to the outline, <= 0 inside; scale = (n, 2) window median and window IQR (readers only); place = names (n), optional: strokes on the same place count as one.
Only the middle 64 x 64 px are judged. Bring at least 40 strokes from many places: under 10 nothing is said, at 20 real ink itself stays open in three tries of four. Reference: 66 moved real clear letters of Paris 4, side B, at 31 places (REF.json); bars set on those, tested on 54 letters at 31 other places."""
import sys, os, json
os.environ.setdefault('OMP_NUM_THREADS', '1'); HRE = os.path.dirname(os.path.abspath(__file__)); REF = f'{HRE}/../REF.json'
LINES = [          # name on the page, kind, the properties under it
    ('layers belong together', 'MUST HAVE', ('link1', 'link2', 'midlink1', 'through')), ('no line runs straight down through all layers', 'MUST NOT', ('link4', 'link8')), ('finest grain as in papyrus', 'MUST HAVE', ('finest_share', 'grain1', 'grain2', 'grain3')),
    ('fibres run on', 'MUST HAVE', ('fibres_run',)), ('no steps or seams', 'MUST NOT', ('steps',)), ('no net of dark lines', 'MUST NOT', ('dark_over_bright_lines', 'dark_lines')), ('strength under 2 px, five depths', 'MUST HAVE', ('fine_l0', 'fine_l4', 'fine_l8', 'fine_l11', 'fine_l14')),
    ('strength 2-4 px, five depths', 'MAY', ('mid_l0', 'mid_l4', 'mid_l8', 'mid_l11', 'mid_l14')), ('brightness, five depths', 'MAY', ('bright_l0', 'bright_l4', 'bright_l8', 'bright_l11', 'bright_l14'))]
BAR = 1.          # in letter-to-letter spreads of real ink
def places(v, pl):
    import numpy as np
    u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(910600); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(1000)]).astype(float); W /= np.maximum(W.sum(1, keepdims=True), 1); return v.mean(0), *np.quantile(W @ v, (.025, .975), axis=0)
def judge(r, cols, pl, say=print):
    """r (n, properties): stats.py's values, painted minus host. -> lines that fail"""
    import numpy as np; R = json.load(open(REF)); mu, sp = (np.array([R[k][c] for c in cols]) for k in ('mean', 'spread')); m, lo, hi = places((r - mu) / sp, pl); a = {c: j for j, c in enumerate(cols)}; bad = []; open_ = []; few = len(r) < 10 or len(set(pl)) < 10; say(f'{len(r)} strokes, {len(set(pl))} places | numbers: distance from moved real ink in its own letter-to-letter spreads, bar {BAR:g}')
    for n, kind, P in LINES:
        J = [a[p] for p in P]; w = 'TOO FEW OR CLOSE' if few else 'FAIL' if any(lo[j] > BAR or hi[j] < -BAR for j in J) else 'PASS' if all(lo[j] > -BAR and hi[j] < BAR for j in J) else 'TOO FEW OR CLOSE'; (bad if w == 'FAIL' else open_ if w != 'PASS' else []).append(n); j = max(J, key=lambda j: abs(m[j])); say(f'  {w:17s}{kind:10s}{n:46s} worst: {cols[j]} {m[j]:+.1f} [{lo[j]:+.1f}, {hi[j]:+.1f}]')
    k = a['LINKNEAR']; one = np.abs(r[:, k]); m, lo, hi = places(r[:, k:k + 1], pl); q = float((one > .5).mean()); w = 'TOO FEW OR CLOSE' if few else 'FAIL' if lo[0] > .9 or hi[0] < -.5 or q > .1 else 'PASS' if hi[0] < .3 and lo[0] > -.3 else 'GAP'; (bad if w == 'FAIL' else open_ if w != 'PASS' else []).append('own pattern'); say(f'  {w:17s}{"MUST HAVE":10s}{"a pattern of its own, not the host used again":46s} follows the host by {m[0]:+.2f} (moved real ink .00, version 9 +1.00, the host turned over -1.00); strokes beyond .5 either way: {q:.0%}, at most 10 %')
    J = [a[p] for _, _, P in LINES for p in P]; far = (np.abs((r[:, J] - mu[J]) / sp[J]) > R['far']).any(1).mean(); say(f'  {"NOTE":17s}{"NOT A BAR":10s}{"single strokes far off, whatever the mean says":46s} {far:.0%} of strokes; real ink {R["far_share"]:.0%} where the limit was set, but up to 26 % on other letters, so it fails nobody')
    b = a['ink_band']; m, lo, hi = places(r[:, b:b + 1], pl); w = 'TOO FEW OR CLOSE' if few else 'SEEN' if lo[0] > 0 else 'NOT SEEN' if hi[0] < mu[b] / 2 else 'TOO FEW OR CLOSE'; say(f'  {w:17s}{"NOT A BAR":10s}{"more fine pattern than bare, layers 8-13, 3-7 px":46s} swing {np.exp(m[0]) - 1:+.0%} [{np.exp(lo[0]) - 1:+.0%}, {np.exp(hi[0]) - 1:+.0%}] over the host; moved real ink {np.exp(mu[b]) - 1:+.0%} (found on Paris 4; 0139 does not show it)')
    return bad, open_
def values(host, X, sd):
    """stats.py's own functions on one stroke, (17, 128, 128) each"""
    import stats as Z, numpy as np; c = Z.CUT; k = ((sd <= 0) & Z.BOX)[c, c]; H, V = (np.ascontiguousarray(np.moveaxis(x, 0, -1).astype(np.float32)[c, c]) for x in (host, X)); b, th = Z.feats(H, k, H, None); b['same_dir'] = 1.; o, _ = Z.feats(V, k, H, th); return [o[n] - (0 if n in ('LINKNEAR', 'SIZE') else b[n]) for n in o], list(o)
def readers(host, ink, bare, sd, scale, pl):
    """readers 511-513, lab seen's score. The stroke must beat its own bare twin, and the twin must stay down: shuffled bare papyrus alone reaches 90 % with these readers"""
    import numpy as np, stats as Z, torch, proof as P; torch.set_num_threads(1); R = json.load(open(REF)); E = []
    for e in (511, 512, 513):
        m, px = P.reader(e); q = [Z.score(m, px.smooth, np.stack([h, i, b]).astype(np.float32), ['h', 'i', 'b'], [], tuple(s), (d <= 0) & Z.BOX, (d <= 0) & Z.BOX)[0] for h, i, b, d, s in zip(host, ink, bare, sd, scale)]; pool = np.sort(R['pool'][str(e)]); q = np.array(q); E.append((np.searchsorted(pool, q, 'left') + np.searchsorted(pool, q, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); y = R['yardstick']; m, lo, hi = places(np.stack([e[:, 1] - e[:, 2], e[:, 2] - e[:, 0]], 1) / y, pl); ws = 'PASS' if lo[0] > .5 else 'FAIL' if hi[0] < .5 else 'TOO FEW OR CLOSE'; wt = 'PASS' if hi[1] < .25 and lo[1] > -.25 else 'FAIL'
    print(f'  {ws:17s}{"MUST HAVE":10s}{"small readers see the ink over its bare twin":46s} {m[0]:.0%} [{lo[0]:.0%}, {hi[0]:.0%}] of moved real ink; bar 50 %'); print(f'  {wt:17s}{"MUST NOT":10s}{"the bare twin looks like ink by itself":46s} {m[1]:.0%} [{lo[1]:.0%}, {hi[1]:.0%}]; bar 25 % either way'); return [n for n, w in (('readers', ws), ('twin', wt)) if w == 'FAIL'], ['readers'] * (ws == 'TOO FEW OR CLOSE')
def end(bad, open_, with_readers): print('RESULT:', 'FAIL: ' + ', '.join(bad) if bad else ('NOT SETTLED: ' + ', '.join(open_)) if open_ else 'every line without a reader passes' + ('' if with_readers else '. That does NOT mean it is ink: moved bare papyrus and the host slid by a few px pass too, upside-down ink is not named. Run with readers')); print("  GAP              argus3's word and the order of the layers (upside-down ink) are not in this version")
if __name__ == '__main__':
    A = sys.argv[1:]; import numpy as np
    if A[0] == 'test':
        z = [np.load(f'{HRE}/../out/STATS_{A[1]}_{p}.npz') for p in range(6)]; r = np.concatenate([q['r'] for q in z]); cols = [str(c) for c in z[0]['cols']]; arms = [str(a) for a in z[0]['arms']]; pl = np.concatenate([q['place'] for q in z]); full = len(A) > 2; good = True
        for a in (A[2:] or [x for x in arms if x not in ('letter',)]):
            bad, op = judge(r[:, arms.index(a)], cols, pl, print if full else (lambda *_: None)); w = a in ('own', 'other', 'far', 'far2', 'own_t', 'upside', 'shift6'); ok = (not bad) if w else bool(bad); good &= ok; print('ok ' if ok else 'BAD', f'{a:8s} should', 'pass: ' if w else 'fail: ', 'fails ' + ', '.join(bad) if bad else 'passes', '| open: ' + ', '.join(op) if op else '')
        print('PASS' if good else 'FAIL', 'half', A[1]); sys.exit(0 if good else 1)
    f = np.load(A[0]); host, ink, bare, sd = (f[k] for k in ('host', 'ink', 'bare', 'sd')); pl = f['place'].astype(str) if 'place' in f else np.arange(len(ink)).astype(str); sys.argv = ['x', 'none']; v = [values(h, i, d) for h, i, d in zip(host, ink, sd)]; bad, op = judge(np.array([a for a, _ in v]), v[0][1], pl)
    if 'readers' in A[1:]: x, y = readers(host, ink, bare, sd, f['scale'], pl); bad += x; op += y
    end(bad, op, 'readers' in A[1:])
