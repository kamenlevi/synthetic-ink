"""real1s.py (lab scale128), the test page: REAL1's program real1.py, unchanged and pinned, with ONE change in front of it: when a training window of a scroll in MOVE is read, its letter labels are moved 9 px up and 9 px left, onto the ink. The public labels of PHerc 0139 and 0814 lie 8.79 px down and right of it (lab ink139 05:30:26, geometry of the public meshes; the judge 05:32:33). Scan, papyrus, windows, recipe, seeds and steps stay.
  fetch LIST LIST_MD5 OUT                         as real1.py
  train NEW OUT K START[,START] RALLP_S           as real1.py; RALLP_S = RALLP with the moved labels
  test                                            self-checks on today's training windows, no score, no reader
Where a moved label is unknown (its old place lies outside the window, off the papyrus or under a mask) it is neither ink nor bare: nothing is learned there. Paris 4's labels lie right and are not touched; PHerc 0500P2's windows give bare papyrus only and stay."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real1 as R; import hashlib, numpy as np
MOVE = {'PHerc0139': (9, 9), 'PHerc0814': (9, 9)}; UNKNOWN = 100; Q = R.Q; R.md5f(R.__file__) == '2e47740436e6102031794438a4e55095' or R.stop('real1.py changed')
def moved(t, p, dy, dx):
    """px (y, x) gets the label that was written at (y + dy, x + dx); 100 = neither ink (128 or more) nor bare (64 or less) where that place is not visible papyrus"""
    o = np.full_like(t, UNKNOWN); h, w = t.shape; o[:h - dy, :w - dx] = np.where(p[dy:, dx:], t[dy:, dx:], UNKNOWN); return o
def patch(D):
    if 'plain' in D.__dict__: return
    D.plain = D.T
    def T(s, n): m = MOVE.get(s.q[n].get('sample')); t = s.plain(n); return moved(np.asarray(t), s.P(n), *m) if m else t
    D.T = T
f0 = Q.frozen
def frozen(): o = f0(); patch(o[0].A.Data); return o
Q.frozen = frozen; R.ARMS['RALLP_S'] = R.ARMS['RALLP']; R.MY = os.path.abspath(__file__)
def cmd_test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); d = MOVE['PHerc0139'][0]; t = np.zeros((40, 50), np.uint8); t[20:30, 20:28] = 200; t[5:9, 30:40] = 90; p = np.ones((40, 50), bool); p[:, 44:] = False; p[34:] = False; o = moved(t, p, d, d)
    say(f'a letter lands {d} px up and left with all its px', d == 9 and (o[20 - d:30 - d, 20 - d:28 - d] == 200).all() and (o == 200).sum() == 80); say('unknown strips are neither ink nor bare', (o[:, 44 - d:] == UNKNOWN).all() and (o[34 - d:] == UNKNOWN).all() and (o[:34 - d, :44 - d] != UNKNOWN).all())
    R2, px, a2, torch = Q.frozen(); Q.frozen(); D, tr, src = R.pack0(a2, px, R2); by = lambda s: [n for n in tr if D.q[n]['sample'] == s]; a, b, c = by('PHerc0139'), by('PHerc0814'), by('PHerc0500P2'); P4 = R2.A.Data(f'{Q.P4D}/kits/kit_P4B', 0); one = lambda w: not np.array_equal(D.plain(w), D.T(w)) and np.array_equal(D.T(w), moved(np.asarray(D.plain(w)), D.P(w), d, d)); u = np.array(D.plain(a[0]))
    say(f"{len(a)} windows of 0139 and {len(b)} of 0814 are moved, once and not twice", len(a) == 51 and len(b) == 3 and all(one(w) for w in a[:6] + b)); say(f'{len(c)} windows of 0500P2 stay and hold no letter for training, Paris 4 stays', all(np.array_equal(D.plain(w), D.T(w)) for w in c) and not set(c) & set(src) and all(np.array_equal(P4.plain(w), P4.T(w)) for w in P4.names[:6])); say('nothing stored was changed', np.array_equal(D.plain(a[0]), u))
    U = px.us(); w = [x for x in a if x in set(src)][:9] + b[:1]; keep = dict(MOVE); MOVE.update({k: (0, 0) for k in MOVE}); old = R.Pool(D, px, U, w, src); MOVE.update(keep); new = R.Pool(D, px, U, w, src); k = [[len(q) for q in z.ink] for z in (old, new)]; say(f'the letters stay the same but for the border: {k[0]} and {k[1]} faint / middle / strong in {len(w)} windows, bare spots {len(old.spots)} and {len(new.spots)}, brightness scale equal', all(abs(x - y) <= 3 + .1 * x for x, y in zip(*k)) and np.array_equal(old.st, new.st) and .85 < len(new.spots) / len(old.spots) < 1.05)
    g, lost, n = [], 0, 0
    for i, x in enumerate(w): p2 = D.P(x); m = p2[:-d, :-d] & p2[d:, d:]; a1, b1 = old.lab[i] == 1, new.lab[i] == 1; g.append(np.array_equal(b1[:-d, :-d][m], a1[d:, d:][m]) and not (b1[:-d, :-d] & ~m).any() and not b1[-d:].any() and not b1[:, -d:].any()); lost += int(a1.sum() - b1.sum()); n += int(a1.sum())
    say(f"every ink px of the trainer's own label map lies exactly {d} px up and left of its old place; lost at a border or off the papyrus: {lost / n:.1%}", all(g) and 0 <= lost / n < .06); say('every px a letter is drawn from is ink on that map', all((new.lab[i].ravel()[j] == 1).all() for L_ in new.ink for i, j in L_))
    import shiftscan as Z; e = []
    for x in w[:9]:
        y0, y1 = Z.window(np.asarray(D.V(x)), D.plain(x), D.P(x)), Z.window(np.asarray(D.V(x)), np.where(D.T(x) == UNKNOWN, 0, D.T(x)), D.P(x))
        if y0 is not None and y1 is not None: e.append((y0[1, Z.R, Z.R], y0[1, Z.R + d, Z.R + d], y1[1, Z.R, Z.R]))
    e = np.mean(e, 0); say(f'layers 8 to 12 on 0139, letter px minus the ring round them, in spreads: {e[0]:+.3f} as they lay, {e[2]:+.3f} moved (the scan of all shifts says {e[1]:+.3f} there)', abs(e[2] - e[1]) < .02)
    say('the arm has the same pools as RALLP, and the record carries this program', R.ARMS['RALLP_S'] == R.ARMS['RALLP'] == ('now', 'new', 'p4') and R.md5f(R.MY) == R.md5f(os.path.abspath(__file__))); print(f'{sum(ok)} of {len(ok)} PASS, {R.foot():.0f} MB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(fetch=R.cmd_fetch, train=R.cmd_train, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
