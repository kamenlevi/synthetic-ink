"""The magnifying glass (PLAN_TEACHING_PAINTER D1 and D6, the judge (56)): A's saved arm-R readers (real ink only, frozen) look at real letters of the selection windows and at their painted twins (twin33.py). None of these readers or painters trained on these windows. Report-only, tuning ground, never a result; tag: painters' strength dial set on these windows' letters (each painter's own fold; the twins are painted by the other one).
Score of a crop: smoothed reader map on the letter's ink px, ranked among the blank px of its window (AUC), the crop pasted into its window. Mean over readers, letters weighted .45 / .35 / .20, 95 % ranges from 2,000 bootstraps over surface components and readers.
D1 (12 readers): REAL, at its place | PAINTED on blank papyrus with A's strength and depth laws | SCRAMBLED, the same values shuffled | BARE, that papyrus unpainted. q = (PAINTED - BARE) / (REAL - BARE): 'seen well' if its range lies above .75, 'badly' if below, else 'open'.
D6 (the 4 readers of seed 1): at the letter's own place, one PART of the real letter replaced by the painted one's, and the reverse. CONTROL = the same replacement between bare papyrus and the painter's own blank paint there. STRENGTH (the checker, 14:14): all of it twice, with the painter's base paint and with MATCHED paint = blank paint + f x (base paint - blank paint), one f per painter and scroll, so that the mean added ink equals real ink's on these letters. Otherwise paint that is only too weak would look like a missing pattern. A part is NAMED only if, in BOTH versions, real-with-painted-part falls (range below 0) AND falls by more than the control's change (range of the difference below 0).
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H) if os.path.exists(f'{os.path.dirname(H)}/main4so.py') else H; sys.path[:0] = [H, P4]; import cv2, numpy as np
NB, MIXW, CTX, Q0 = 2000, np.array([.45, .35, .20]), 64, .75; PARTS = ('fine pattern, below 1 px', 'middle pattern, 1-4 px', 'coarse pattern, above 4 px', 'edge zone, 3 px each side', 'core of the stroke', 'halo outside the stroke', '7 layers with most ink', 'other 10 layers')
blur = lambda a, s: np.moveaxis(cv2.GaussianBlur(np.ascontiguousarray(np.moveaxis(a, 0, -1)), (0, 0), s, borderType=cv2.BORDER_REFLECT), -1, 0)
def swap(a, b, part, M, sd, q):
    """a with one part of b inside the halo M; float (17,h,w); a == b outside M"""
    i = PARTS.index(part)
    if i < 3: lo = {0: None, 1: 1., 2: 4.}[i]; d = b - a; l1, l4 = blur(d, 1.), blur(d, 4.); e = (d - l1, l1 - l4, l4)[i]; return np.where(M, a + e, a)
    if i < 6: z = (np.abs(sd) <= 3, sd < -3, sd > 3)[i - 3] & M; return np.where(z, b, a)
    top = np.zeros(17, bool); top[np.argsort(-np.abs(q))[:7]] = True; top = top if i == 6 else ~top; return np.where(top[:, None, None] & M, b, a)
def box(y, x):
    """the crop with >= 64 px of context, its sides on the window's 8-px grid (the reader halves the picture three times), so its map equals the whole window's"""
    f = lambda v: (max(0, (v - CTX) // 8 * 8), min(1024, -(-(v + 160 + CTX) // 8) * 8)); return *f(y), *f(x)
def boot(b, g, nr):
    """weights over letters (first row: all) and over readers, places and readers redrawn"""
    u, g = np.unique(np.asarray(g), return_inverse=True); b = np.asarray(b); r = np.random.default_rng(561); G = len(u); n = np.concatenate([np.ones((1, G)), np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(NB)])]); W = n[:, g].astype(float)
    for i in range(3): s = W[:, b == i].sum(1, keepdims=True); W[:, b == i] *= np.divide(MIXW[i], s, out=np.zeros_like(s), where=s > 0)
    return W / W.sum(1, keepdims=True), np.concatenate([np.full((1, nr), 1 / nr), r.multinomial(nr, np.full(nr, 1 / nr), NB) / nr])
def lev(S, n, B): return np.einsum('bi,ri,br->b', B[0], S[n], B[1])
rg = lambda v: [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]
def read(S1, S6, b, g):
    """S1 / S6 = {name: (readers, letters) AUC} -> everything printed"""
    O = dict(letters=len(b), places=len(set(g)), D1={}, D6={}); b = np.asarray(b); g = np.asarray(g)
    def d1(ok):
        B = boot(b[ok], g[ok], len(S1['REAL'])); L = {n: lev({n: S1[n][:, ok]}, n, B) for n in S1}; r, p, s = L['REAL'] - L['BARE'], L['PAINTED'] - L['BARE'], L['SCRAMBLED'] - L['BARE']; q = rg(p / np.where(r > .01, r, np.nan)); return dict(level={n: rg(v) for n, v in L.items()}, real=rg(r), painted=rg(p), scrambled=rg(s), painted_minus_scrambled=rg(p - s), q=q, q_undefined=float(np.mean(~(r[1:] > .01))), word='seen well' if q[1] > Q0 else 'seen badly' if q[2] < Q0 else 'open')
    O['D1']['ALL'] = d1(np.ones(len(b), bool)); O['D1'] |= {n: d1(b == i) for i, n in enumerate(('faint', 'mid', 'strong')) if (b == i).sum() > 10 and len(set(g[b == i])) > 3}
    B = boot(b, g, len(S6['REAL'])); L = {n: lev(S6, n, B) for n in S6}; O['D6']['own place'] = {n: rg(L[n]) for n in ('REAL', 'PAINTED', 'NOINK', 'BARE', 'BLANKPAINT')}
    O['D6']['own place']['MATCHED'] = rg(L['MATCHED'])
    for p in PARTS:
        c = L[f'B<{p}'] - L['BARE']; V = {}
        for v, P_ in (('base', 'PAINTED'), ('matched', 'MATCHED')): x = L[f'R<{p} {v}'] - L['REAL']; V[v] = dict(real_with_painted_part=rg(x), painted_with_real_part=rg(L[f'P<{p} {v}'] - L[P_]), beyond_control=rg(x - c))
        O['D6'][p] = V | dict(control=rg(c), named=all(q['real_with_painted_part'][2] < 0 and q['beyond_control'][2] < 0 for q in V.values()))
    return O
def show(O):
    f = lambda d: f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]'; print(f"MAGNIFYING GLASS: {O['letters']} letters, {O['places']} places. Tuning ground, report-only, not a result. Tag: painters' strength dial set on these windows' letters.")
    for n, d in O['D1'].items(): print(f"D1 {n:7s} over bare papyrus: real {f(d['real'])}, painted {f(d['painted'])}, scrambled {f(d['scrambled'])} | q {d['q'][0]:.2f} [{d['q'][1]:.2f}, {d['q'][2]:.2f}]: {d['word']}" + (f" ({d['q_undefined']:.0%} of the bootstraps had no real effect to divide by)" if d['q_undefined'] else ''))
    print('D6 at the own place:', {k: f(v) for k, v in O['D6']['own place'].items()})
    for p in PARTS:
        d = O['D6'][p]; print(f"D6 {p:28s} control {f(d['control'])}{'   NAMED (both strengths)' if d['named'] else ''}")
        for v in ('base', 'matched'): print(f"     {v:8s} real with painted part {f(d[v]['real_with_painted_part'])} | painted with real part {f(d[v]['painted_with_real_part'])}")
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'twins', 'laws', 'unit', 'weights', 'out')]; p.add_argument('--device', default='cpu'); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); p.add_argument('--readers', default=','.join(f'{c}:{s}' for c in ('0A', '0B', '1A', '1B') for s in (1, 2, 3))); a = p.parse_args(); assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'
    import a3data as A, torch, stem3, twin33 as TW, main4so as M4, uselaw as U; cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision(); z = np.load(f'{a.twins}/TWINS.npz'); I = z['items'][:a.limit]; assert a.dry or A.md5f(a.laws) == M4.LAWS_MD5, 'REFUSED: other laws'; Lw = json.load(open(a.laws)); un = np.load(a.unit); inkp = un['ink']; u = lambda v: v @ un['real'] / (un['ink'] @ un['real']); t0 = time.time(); PK, TP = {}, {}
    for f in sorted(set(I[:, 0].tolist())): PK[f] = cg5.Pack(a.pack, f, 'inner'); TP[f] = dict(np.load(f'{a.twins}/TWIN_f{f}.npz')); m = json.loads(str(TP[f]['meta'])); assert m['twins'] == A.md5f(f'{a.twins}/TWINS.npz') and (a.dry or not m['dry']) and m['painter'] == 1 - f, 'REFUSED: other twins'
    C1, C6, b, g, where = [], [], [], [], []
    for i, r in enumerate(I):
        f = int(r[0]); P = PK[f]; K, M, src, (w, wb), (h, hb) = TW.crop(P, r); t = TP[f]; j = int(np.flatnonzero(t['at'] == i)[0]); o = slice(t['off'][j], t['off'][j + 1]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); put = lambda x, v: (lambda y: (y.__setitem__((slice(None), M), v), y)[1])(x.copy())
        V, B = (np.array(P.sv[k][(slice(None),) + s], np.float32) for k, s in ((w, wb), (h, hb))); G, Z, Bz = put(V, t['own_ink'][:, o]), put(V, t['own_none'][:, o]), put(B, t['host_none'][:, o]); d = t['host_ink'][:, o].astype(np.float64) - t['host_none'][:, o]; pr = d[:, K[M]].mean(1); tab = np.array([u(M4.mv(pr, k)) for k in range(-9, 10)]); sc = P.w[w]['sample']; e = None
        for n in range(50):
            q = np.random.default_rng([5606, i, n]); k0 = U.shift(q, Lw['depth'][f'{1 - f} {sc}']); _, _, k, fac, _ = U.draw(Lw, 1 - f, sc, tab, k0, int(q.integers(2 ** 62)))
            if k is not None: e = fac * M4.mv(d, k); break
        if e is None: continue
        sh = np.random.default_rng([5607, i]).permutation(e.ravel()).reshape(e.shape); C1.append(dict(REAL=(w, wb, V), PAINTED=(h, hb, put(B, B[:, M] + e)), SCRAMBLED=(h, hb, put(B, B[:, M] + sh)), BARE=(h, hb, B))); c = (w, wb, V, G, Z, h, hb, B, Bz, M, sd, (1 - f, sc), float(inkp @ (V - Z)[:, K].mean(1)), float(inkp @ (G - Z)[:, K].mean(1)))
        C6.append(c); b.append(int(r[1])); g.append(P.unit[w]); where.append((f, K))
    key = [c[11] for c in C6]; fac = {k: float(np.clip(np.mean([c[12] for c in C6 if c[11] == k]) / np.mean([c[13] for c in C6 if c[11] == k]), .2, 5)) for k in set(key)}; print('strength factor for MATCHED paint:', {f'painter {k[0]}, {k[1]}': round(v, 2) for k, v in sorted(fac.items())}, flush=True)
    def variants(c):
        w, wb, V, G, Z, h, hb, B, Bz, M, sd, k, _, _ = c; Gm = np.where(M, Z + fac[k] * (G - Z), V); o = dict(REAL=(w, wb, V), PAINTED=(w, wb, G), MATCHED=(w, wb, Gm), NOINK=(w, wb, Z), BARE=(h, hb, B), BLANKPAINT=(h, hb, Bz))
        for q in PARTS: o |= {f'R<{q} base': (w, wb, swap(V, G, q, M, sd, inkp)), f'R<{q} matched': (w, wb, swap(V, Gm, q, M, sd, inkp)), f'P<{q} base': (w, wb, swap(G, V, q, M, sd, inkp)), f'P<{q} matched': (w, wb, swap(Gm, V, q, M, sd, inkp)), f'B<{q}': (h, hb, swap(B, Bz, q, M, sd, inkp))}
        return o
    print(f'{len(b)} letters ready, {len(I) - len(b)} left out (no strength to paint), {time.time() - t0:.0f} s', flush=True); rd = [q.split(':') for q in a.readers.split(',')]; S1 = {n: np.full((len(rd), len(b)), np.nan) for n in C1[0]}; one = [i for i, q in enumerate(rd) if q[1] == '1']; S6 = {n: np.full((len(one), len(b)), np.nan) for n in variants(C6[0])}; st = {f: {i: None for i in range(P.N)} for f, P in PK.items()}
    class D1: pass
    for f, P in PK.items():
        D = type('D', (), dict(V=staticmethod(lambda n, P=P: P.sv[P.names.index(n)]), P=staticmethod(lambda n, P=P: P.pap[P.names.index(n)])))
        for i, n in enumerate(P.names): st[f][i] = px.norm_stats(D, [n], {})[0]
    need = sorted({(where[i][0], w) for i, c in enumerate(C6) for w in (c[0], c[5])}); blank = {k: px.allow_of(PK[k[0]].t[k[1]], PK[k[0]].pap[k[1]]) for k in need}
    for ri, (c, s) in enumerate(rd):
        net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(f'{a.weights}/a3-main-{c.lower()}/out/weights/A3__R__{c}__s{s}.pt', map_location='cpu')); net = net.to(a.device).eval(); sb = {k: np.sort(px.smooth(px.infer(net, PK[k[0]].sv[k[1]], st[k[0]][k[1]], a.device))[blank[k]]) for k in need}
        def score(f, K, q):
            w, (ys, xs), X = q; y0, y1, x0, x1 = box(ys.start, xs.start); v = np.array(PK[f].sv[w][:, y0:y1, x0:x1]); s = (slice(ys.start - y0, ys.start - y0 + 160), slice(xs.start - x0, xs.start - x0 + 160)); v[(slice(None),) + s] = np.clip(np.rint(X), 0, 255).astype(np.uint8); return float(px.rank_in(sb[f, w], px.smooth(px.infer(net, v, st[f][w], a.device))[s][K]).mean())
        for i, (f, K) in enumerate(where):
            for n, q in C1[i].items(): S1[n][ri, i] = score(f, K, q)
            if ri in one:
                for n, q in variants(C6[i]).items(): S6[n][one.index(ri), i] = S1[n][ri, i] if n in ('REAL', 'BARE') else score(f, K, q)
        print(f'reader {c} s{s} done, {time.time() - t0:.0f} s', flush=True)
    O = read(S1, S6, b, g); show(O); json.dump(O | dict(matched_factor={str(k): v for k, v in fac.items()}, code=A.md5f(os.path.abspath(__file__)), twins=A.md5f(f'{a.twins}/TWINS.npz'), readers=a.readers, dry=a.dry), open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out); np.savez(a.out[:-5] + '_letters.npz', b=b, g=np.array(g), **{f'D1 {k}': v for k, v in S1.items()}, **{f'D6 {k}': v for k, v in S6.items()})
if __name__ == '__main__': main()
