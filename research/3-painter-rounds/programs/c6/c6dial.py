"""lab c6 c6dial.py: C6's NEIGHBOUR-AWARE BRIGHTNESS DIAL and its build on T1R0 (the test rules cd113b9a 3 (b), (274a) ba03a933; (269) b383b180 3). New file; nothing frozen is edited.
C6 = T1R0 (train3p4r2 6dacd7bb, imported UNCHANGED, its build(..., 'T1R0')) with train3arms15's FE2 neighbour mechanism switched on at P_FE3 > 0 (module global X15.P_FE3, read by Swap.neigh at call time).
WHY A DIAL: train3arms15 paints a letter's two views AND its neighbours through the module function fe2x -> fe3, whose strength is the module global F_FE3. lab p4tune's dial_bright (a6196263) assumed exactly two
  fe2x calls per pair (view a, view b) and stops on a third (a neighbour's). This dial knows the ROLE of every fe2x call:
    role 'a' / 'b' = the 1st / 2nd fe2x call of a duo_fe2 call (duo_fe2 computes Da, Db once, for the accepted pair only, before any neighbour);
    role 'n'       = any fe2x call made while Swap.neigh runs (one per placed neighbour; neigh_for = 'a' for the 1st neigh call of the pair (KX = Ka), 'b' for the 2nd (KX = Kb)).
  Each role has its own F: F_letter (roles a / b) and F_neigh (role n). For C6 both are the arm's F (T1R0: f_cell('T') = 1.36 x C.G8 / M0.G8 = 1.6279). The known-bad of (274) 3 (b3) sets F_neigh = M0's 1.36.
  If a role's F equals X15.F_FE3 the original fe2x is called untouched (pass-through, so the stream is byte-equal by construction); otherwise F_FE3 is set for that one call and restored (try / finally).
  The dial draws no random number and never touches the trainer's rng: Swap.neigh's coin and placement draws are the frozen code's own.
HOW IT HOOKS (no frozen file edited): X15.fe2x (module attribute: duo_fe2 and neigh look it up at call time); pp.duo_fe2 and pp.neigh as INSTANCE attributes of the swapped pool object (instance attributes win over
  Swap's methods; duo calls s.duo_fe2, duo_fe2 calls s.neigh); the batch source is wrapped by KAt (at(k) records k and resets the pair counter, then the inner at(k); batch(rng) as MixB).
LOG ((274) 3 (b1): 'the F used for every painted item, letters and neighbours'): one row per fe2x call: k, pair (n-th duo_fe2 call in batch k), role, neigh_for, F, s (the surface layer), area of K, sE (mean over m of
  E's column sums: FE3's k = F x sE / KREF_H). Rows go to memory (rows) and, if flog is set, are appended as JSON lines to flog after each at(k) (C.Ahead's forked helpers write their own k; read() dedupes by (k, pair, idx)).
  keep=True (audits only) also keeps each neighbour's (Kq, D, d, sX, F) in s.nb for the current duo call.
NEIGHBOUR RULE ((274b) b16b0a05, option B): C6 uses neigh=make_neigh(X15, pp, px, strict=True), the (255f)-strict copy; neigh=None keeps the frozen Swap.neigh (audit known-bad and self-test only).
"""
import os, sys, json
import numpy as np
def set_p(X15, p):
    p = float(p); 0.0 <= p <= 1.0 or sys.exit(f'REFUSED: P_FE3 {p} outside [0, 1]'); X15.MODE == 'FE3' or sys.exit('REFUSED: MODE is not FE3 (call after the paint source is built)'); X15.P_FE3 = p; return p
class KAt:
    """batch source wrapper: records k for the dial, then the inner at(k); batch(rng) as MixB (own counter)"""
    def __init__(s, z, dial): s.z, s.d, s.k = z, dial, 0
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        s.d.begin(k)
        try: return s.z.at(k)
        finally: s.d.end(k)
class C6Dial:
    def __init__(s, X15, pp, F_letter, F_neigh, flog=None, keep=False, neigh=None):
        s.X, s.pp, s.Fl, s.Fn, s.flog, s.keep, s.neigh_fn = X15, pp, float(F_letter), float(F_neigh), flog, keep, neigh
        s.k, s.pair, s.nab, s.in_neigh, s.nn, s.neigh_for, s.rows, s.buf, s.nb, s.calls = -1, -1, 0, False, 0, None, [], [], [], dict(a=0, b=0, n=0, neigh_calls=0)
    def begin(s, k): s.k, s.pair, s.buf = int(k), -1, []
    def end(s, k):
        if s.flog and s.buf:
            with open(s.flog, 'a') as f: f.write(''.join(json.dumps(r) + '\n' for r in s.buf))
        s.buf = []
    def install(s, z):
        X, D, pp = s.X, s, s.pp; s._fe2x = X.fe2x; cls = type(pp); s._duo, s._neigh = cls.duo_fe2, (cls.neigh if s.neigh_fn is None else s.neigh_fn)
        'duo_fe2' not in pp.__dict__ and 'neigh' not in pp.__dict__ or sys.exit('REFUSED: dial already installed')
        def fe2x(B, E, m, s_, K):
            if D.in_neigh: role = 'n'
            else: D.nab += 1; D.nab <= 2 or sys.exit('DIAL: a third letter fe2x call in one duo_fe2 call'); role = 'ab'[D.nab - 1]
            F = D.Fn if role == 'n' else D.Fl; D.calls[role] += 1; mm = np.asarray(m, bool)
            sE = float(np.asarray(E, np.float64)[:, mm].sum(0).mean()) if mm.any() else None
            r = dict(k=D.k, pair=D.pair, idx=len(D.buf), role=role, neigh_for=D.neigh_for if role == 'n' else None, F=F, s=int(s_), area=int(np.asarray(K, bool).sum()), sE=sE); D.buf.append(r); D.rows.append(r)
            if F == X.F_FE3: o = D._fe2x(B, E, m, s_, K)
            else:
                F0 = X.F_FE3; X.F_FE3 = F
                try: o = D._fe2x(B, E, m, s_, K)
                finally: X.F_FE3 = F0
            if role == 'n' and D.keep: D.cur = (np.array(K, bool), np.array(o), F, int(s_))
            return o
        def duo_fe2(r):
            D.pair += 1; D.nab = 0; D.nn = 0; D.nb = []
            return D._duo(pp, r)
        def neigh(r, KX, KY, box, B, sX, i, j):
            D.neigh_for = 'ab'[D.nn] if D.nn < 2 else sys.exit('DIAL: a third neigh call in one duo_fe2 call'); D.nn += 1; D.calls['neigh_calls'] += 1; D.in_neigh = True; D.cur = None
            try: g = D._neigh(pp, r, KX, KY, box, B, sX, i, j)
            finally: D.in_neigh = False
            if g is not None and D.keep: D.cur is not None or sys.exit('DIAL: a neighbour without its fe2x call'); D.nb.append(dict(for_view=D.neigh_for, K=D.cur[0], D=D.cur[1], F=D.cur[2], s=D.cur[3], d=float(g[2])))
            return g
        X.fe2x = fe2x; pp.duo_fe2 = duo_fe2; pp.neigh = neigh; return KAt(z, s)
    def uninstall(s): s.X.fe2x = s._fe2x; del s.pp.duo_fe2; del s.pp.neigh
    def info(s): return dict(neigh='frozen Swap.neigh' if s.neigh_fn is None else getattr(s.neigh_fn, 'rule', 'copy'), F_letter=s.Fl, F_neigh=s.Fn, P_FE3=float(s.X.P_FE3), calls=dict(s.calls), rule='role a / b = 1st / 2nd fe2x call of duo_fe2; role n = fe2x inside Swap.neigh; F per role; pass-through when F == X15.F_FE3')
def read(flog):
    """flog -> rows, deduped by (k, pair, idx) (C.Ahead's parent also draws batch 0 once); refuses on a conflicting duplicate"""
    out = {}
    for ln in open(flog):
        r = json.loads(ln); key = (r['k'], r['pair'], r['idx'])
        if key in out: out[key] == r or sys.exit(f'REFUSED: conflicting log rows at {key}')
        out[key] = r
    return [out[q] for q in sorted(out)]
def make_neigh(X15, pp, px, strict):
    """a COPY of train3arms15 ebc6a6be Swap.neigh (L237-261), its lines unchanged except ONE (marked C6): with strict=True a neighbour's K must lie on box == 0 (the paint pool's blank label AFTER (255f)'s strict
    relabel, so off BD = dil((T >= 64) | ~P, 8)) instead of box in {0, 255}. strict=False is the frozen rule (self-test: byte-equal to Swap.neigh). Closures of swapped() are rebuilt from the same objects:
    ink = pp.ink_, ids = ink.I[:, 2], moved = X15._mv (the module's byte-for-byte copy of swapped's moved), un = swapped's un. Module globals (P_FE3, MODE, CTX_*, CM_FE2, PI_NB, canvas, fe2x) are read from X15 at call time.
    Returns an unbound function f(s, r, KX, KY, box, B, sX, i, j) with Swap.neigh's signature, for C6Dial(neigh=...)."""
    import cv2; ink = pp.ink_; ids = ink.I[:, 2]; moved = X15._mv; un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); X = X15
    def neigh(s, r, KX, KY, box, B, sX, i, j):
        X.CTX_Q is not None or (_ for _ in ()).throw(AssertionError('FE2: CTX_Q not written in'))
        if (((box > 0) & (box != 255)) & ~cv2.dilate(KX.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & X.canvas(KX)).any() or r.random() >= (X.P_FE3 if X.MODE == 'FE3' else (X.CTX_T - X.CTX_Q) / ((1 - X.CTX_Q) * X.PI_NB)): return None
        d = X.CTX_D[int(r.integers(len(X.CTX_D)))]; dX = cv2.distanceTransform((~KX).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); cY = X.canvas(KY); cx0 = np.argwhere(KX).mean(0)
        okb = (box == 0) if strict else ((box == 0) | (box == 255))      # C6: the one changed line (frozen: ~((box == 0) | (box == 255)) inline below)
        for _ in range(12):
            q, f, _, _ = ink.use(r, False, X.CM_FE2)
            if ids[q] in (ids[i], ids[j]) or ink.sc[q] != ink.sc[i]: continue
            Kq0 = ink.lab[q] == 1; nq = int(Kq0.sum())
            if not nq: continue
            cq = np.argwhere(Kq0).mean(0)
            for _ in range(16):
                th = r.random() * 2 * np.pi; u = np.array([np.sin(th), np.cos(th)])
                for t in range(0, 140):
                    dy, dx = (int(v) for v in np.rint(cx0 + t * u - cq))
                    if max(abs(dy), abs(dx)) >= 160: break
                    Kq = moved(Kq0, dy, dx, False)
                    if Kq.sum() != nq or (Kq & KX).any(): continue
                    dm = float(dX[Kq].min())
                    if dm < d - 1: continue
                    if dm > d + 1 or (Kq & (cY | KY)).any() or (Kq & ~okb).any(): break
                    mq = moved(un(ink.M, q), dy, dx, False); E = np.zeros((px.NL, 160, 160), np.float32); E[:, un(ink.M, q)] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[q]])
                    return Kq, X.fe2x(B, moved(E, dy, dx, 0), mq, sX, Kq), d
        return None
    neigh.rule = 'copy of Swap.neigh, K on box == 0 ((255f) strict)' if strict else 'copy of Swap.neigh, frozen rule (box in {0, 255})'
    return neigh
