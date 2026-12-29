"""GLASS2 IN PARTS (glass2.py 68c1344d; each reader saved unprinted in OUT_rows, no new reader started that would not fit into --minutes; nothing is read before all are in). GLASS2: what do readers trained on real ink miss in our paint? The clean version of GLASS33 D6, and the first sieve for the painter versions (PLAN_BETTER_FASTER.md). The 33 selection windows' letters only (free for diagnosis), A's 12 frozen arm-R readers. Report-only, tuning ground, NEVER a result; a lead at most. The sieve may only DROP versions.
WHY NEW: in GLASS33 D6 the papyrus under the painted letter was rebuilt by the painter, and rebuilt papyrus alone raised the score. Here every crop stands on REAL bare papyrus (the twin list's host spot), and every 'real part' has a 'bare part' beside it.
CROPS of a letter, outline K, painted area M, host spot H:
 REAL own place | BARE H untouched | TODAY H + today's training paint (the twin's saved letter, depth law, strength at the scroll's cap as in the gate) | X2 the same at twice the strength (diagnosis only) | P3 P4 P34 TODAY changed by paintv.py (law of the training half; fold 1 takes 1A's and 1B's in turn)
 MOVED the real letter's pixels in M, moved onto H (per layer: level and spread of the papyrus round it fitted to H's) | MOVEDBARE the same with bare papyrus from another spot of the same scroll and fold: same seam, same fitting, no ink
 T<real p>, T<bare p> TODAY with part p taken from MOVED / from MOVEDBARE | M<bare p> MOVED with part p taken from MOVEDBARE            parts p as in GLASS33 (its swap())
SCORE as GLASS33: smoothed answer on K ranked among the window's blank px, crop pasted into its window; letters .45/.35/.20 by class; 2,000 redraws of places and readers. First block 12 readers, part crops the 4 readers of seed 1.
LINES, fixed before the run:
 A INK OR PLACE: REAL - BARE, MOVED - MOVEDBARE, MOVEDBARE - BARE. If MOVED - MOVEDBARE takes in 0, the place and not the ink carries the real letters' score: then B is only printed.
 B MISSING PART p: gain = T<real p> - T<bare p>, loss = MOVED - M<bare p>. 'a lead' only if both ranges lie above 0, at 99.4 % (8 parts).
 C STRENGTH: X2 - TODAY.
 D SIEVE (the test rules: version - TODAY, 95 %. It may drop only if the readers see a real letter's ink on another spot clearly better than today's paint: (MOVED - MOVEDBARE) - (TODAY - BARE), lower end above 0. Then DROPPED if the version's mean is not above 0. Else nothing is dropped. Kept = 'not dropped', never 'better'.
"""
import argparse, hashlib, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); P4 = os.path.dirname(H); sys.path[:0] = [H, P4]; import cv2, numpy as np, glass33 as Q, diag_ct as DC, paintv as V
MAIN = ('REAL', 'BARE', 'TODAY', 'X2', 'P3', 'P4', 'P34', 'MOVED', 'MOVEDBARE'); VERS = ('P3', 'P4', 'P34'); PARTN = [f'{k} {p}' for p in Q.PARTS for k in ('T<real', 'T<bare', 'M<bare')]
def rng(v, q=95): a = (100 - q) / 2; return [float(v[0]), *map(float, np.percentile(v[1:], [a, 100 - a]))]
def read(S, b, g, one):
    """S = {name: (12 or 4 readers, letters)} -> lines A-D"""
    B12, B4 = Q.boot(b, g, 12 if S['REAL'].shape[0] == 12 else S['REAL'].shape[0]), Q.boot(b, g, len(one)); L = {n: Q.lev(S, n, B12) for n in MAIN}; l4 = {n: Q.lev(S, n, B4) for n in PARTN}; m4 = Q.lev({'x': S['MOVED'][one]}, 'x', B4); d = lambda x, y, q=95: rng(L[x] - L[y], q); O = dict(letters=len(b), places=len(set(g)), level={n: rng(L[n]) for n in MAIN})
    O['A'] = dict(real=d('REAL', 'BARE'), moved=d('MOVED', 'MOVEDBARE'), seam=d('MOVEDBARE', 'BARE'), today=d('TODAY', 'BARE')); O['A']['word'] = 'the ink carries it' if O['A']['moved'][1] > 0 else 'THE PLACE MAY CARRY IT: B is only printed'
    k = rng((L['MOVED'] - L['MOVEDBARE']) - (L['TODAY'] - L['BARE'])); O['A']['sieve'] = k; O['A']['sieve_may_drop'] = bool(k[1] > 0)
    O['B'] = {p: dict(gain=rng(l4[f'T<real {p}'] - l4[f'T<bare {p}'], 99.4), loss=rng(m4 - l4[f'M<bare {p}'], 99.4)) for p in Q.PARTS}
    for v in O['B'].values(): v['lead'] = bool(O['A']['moved'][1] > 0 and v['gain'][1] > 0 and v['loss'][1] > 0)
    O['C'] = d('X2', 'TODAY'); O['D'] = {v: dict(diff=d(v, 'TODAY'), word='not dropped' if d(v, 'TODAY')[0] > 0 or not O['A']['sieve_may_drop'] else 'DROPPED') for v in VERS}; return O
def show(O, n='ALL'):
    f = lambda d: f'{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]'; print(f"GLASS2 {n}: {O['letters']} letters, {O['places']} places. Tuning ground, report-only, a lead at most."); a = O['A']; print(f" A  real - bare {f(a['real'])} | real letter moved - bare moved {f(a['moved'])} | moving alone {f(a['seam'])} | today's paint - bare {f(a['today'])} -> {a['word']} | real moved beyond today's paint {f(a['sieve'])}: the sieve {'may drop' if a['sieve_may_drop'] else 'MAY NOT DROP ANYTHING'}")
    for p, v in O['B'].items(): print(f" B  {p:28s} today's paint gains from the real part {f(v['gain'])} | the real letter loses without it {f(v['loss'])}{'   A LEAD' if v['lead'] else ''}")
    print(f" C  twice the strength {f(O['C'])}"); [print(f" D  {v} - today's paint {f(q['diff'])} {q['word']}") for v, q in O['D'].items()]
def fit(X, N, sx, B, NB, sb): return (X - X[:, N].mean(1)[:, None, None]) * (sb / sx) + B[:, NB].mean(1)[:, None, None]
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'twins', 'laws', 'unit', 'v2', 'lawdir', 'weights', 'out')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--minutes', type=float, default=1e9); p.add_argument('--dry', action='store_true'); p.add_argument('--readers', default=','.join(f'{c}:{s}' for c in ('0A', '0B', '1A', '1B') for s in (1, 2, 3))); a = p.parse_args(); assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'; assert not os.path.exists(a.out), 'REFUSED: read once already'
    import a3data as A, torch, stem3, twin33 as TW, main4so as M4, uselaw as U; cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision(); torch.set_num_threads(2); cv2.setNumThreads(1); z = np.load(f'{a.twins}/TWINS.npz'); I = z['items']; I = I[np.sort(np.random.default_rng(1).permutation(len(I))[:a.limit])] if a.limit else I; full = z['items']; assert A.md5f(a.laws) == M4.LAWS_MD5, 'REFUSED: other laws'; Lw = json.load(open(a.laws)); V2 = json.load(open(a.v2)); w = DC.lean(np.load(a.unit))[0]; law = {c: json.load(open(f'{a.lawdir}/LAW_{c}.json'))['law'] for c in ('0B', '1A', '1B')}; t0 = time.time(); PK, TP = {}, {}
    for f in (0, 1): PK[f] = cg5.Pack(a.pack, f, 'inner'); TP[f] = dict(np.load(f'{a.twins}/TWIN_f{f}.npz')); m = json.loads(str(TP[f]['meta'])); assert m['twins'] == A.md5f(f'{a.twins}/TWINS.npz') and not m['dry'] and m['painter'] == 1 - f, 'REFUSED: other twins'
    st = {f: [px.norm_stats(type('D', (), dict(V=staticmethod(lambda n, P=P: P.sv[P.names.index(n)]), P=staticmethod(lambda n, P=P: P.pap[P.names.index(n)]))), [n], {})[0] for n in P.names] for f, P in PK.items()}; C, b, g, left = [], [], [], 0; ids = {tuple(r): k for k, r in enumerate(full.tolist())}
    for r in I:
        i = ids[tuple(r.tolist())]; f = int(r[0]); P = PK[f]; K, M, _, (wn, wb), (h, hb) = TW.crop(P, r); t = TP[f]; j = int(np.flatnonzero(t['at'] == i)[0]); o = slice(t['off'][j], t['off'][j + 1]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5); cut = lambda k, s: np.array(P.sv[k][(slice(None),) + s], np.float32); ring = (sd >= 16) & (sd <= 34)
        free = lambda k, s: ring & P.pap[k][s] & (P.t[k][s] <= 64); sc = P.w[wn]['sample']; R, B = cut(wn, wb), cut(h, hb); q = np.random.default_rng([5806, i]); d = t['host_ink'][:, o] - t['host_none'][:, o]; e = M4.mv(d.astype(np.float64), U.shift(q, Lw['depth'][f'{1 - f} {sc}'])); E = np.zeros_like(B); E[:, M] = e; iqr = float(st[f][h][1]); lv = float((w @ E[:, K]).mean() / iqr); s = V2['S'][sc]; tv = max(s['t'] + s['ts'] * q.standard_normal(), V2['floor'])
        oth = [x for x in q.permutation(np.flatnonzero(full[:, 0] == f)) if P.w[int(full[x, 6])]['sample'] == P.w[h]['sample'] and P.unit[int(full[x, 6])] != P.unit[h]][:40]; Bz = None
        for x in oth:
            h2, y2, x2 = map(int, full[x, 6:9]); s2 = (slice(y2, y2 + 160), slice(x2, x2 + 160))
            if (P.pap[h2][s2] & (P.t[h2][s2] <= 64))[M].all() and free(h2, s2).sum() >= 200: Bz = (h2, s2); break
        if Bz is None or lv <= 1e-2 or min(free(wn, wb).sum(), free(h, hb).sum()) < 200: left += 1; continue
        e = (e * np.clip(tv / lv, 0, 12)).astype(np.float32); put = lambda x, v: (lambda y: (y.__setitem__((slice(None), M), v[:, M] if v.ndim == 3 else v), y)[1])(x.copy()); NB = free(h, hb); mv = put(B, fit(R, free(wn, wb), float(st[f][wn][1]), B, NB, iqr)); mb = put(B, fit(cut(*Bz), free(*Bz), float(st[f][Bz[0]][1]), B, NB, iqr)); td = put(B, B[:, M] + e); Lc = law['0B' if f == 0 else ('1A', '1B')[i % 2]]
        o = dict(REAL=(wn, wb, R), BARE=(h, hb, B), TODAY=(h, hb, td), X2=(h, hb, put(B, B[:, M] + 2 * e)), MOVED=(h, hb, mv), MOVEDBARE=(h, hb, mb)) | {v: (h, hb, put(B, B[:, M] + V.apply(v, Lc, B, K, M, e, iqr, w, np.random.default_rng([5807, i, int(v[1:])])))) for v in VERS}
        for p_ in Q.PARTS: o |= {f'T<real {p_}': (h, hb, Q.swap(td, mv, p_, M, sd, w)), f'T<bare {p_}': (h, hb, Q.swap(td, mb, p_, M, sd, w)), f'M<bare {p_}': (h, hb, Q.swap(mv, mb, p_, M, sd, w))}
        assert all((x[2][:, ~M] == B[:, ~M]).all() for n, x in o.items() if n != 'REAL'), 'papyrus outside the painted area changed'; C.append((f, K, o, sc)); b.append(int(r[1])); g.append(f'{f} {P.unit[wn]}')
    lev = lambda n: np.mean([float((w @ (c[2][n][2] - c[2]['BARE'][2])[:, c[1]]).mean() / st[c[0]][c[2][n][0]][1]) for c in C]); print(f'{len(C)} letters ready, {left} left out, {time.time() - t0:.0f} s | strength added at the stroke: ' + ', '.join(f'{n} {lev(n):+.3f}' for n in ('TODAY', 'X2', *VERS, 'MOVED', 'MOVEDBARE')), flush=True)
    rd = [x.split(':') for x in a.readers.split(',')]; one = [k for k, x in enumerate(rd) if x[1] == '1']; S = {n: np.full((len(rd), len(C)), np.nan) for n in MAIN} | {n: np.full((len(one), len(C)), np.nan) for n in PARTN}; blank = {(f, k): px.allow_of(P.t[k], P.pap[k]) for f, P in PK.items() for k in {c[2][n][0] for c in C if c[0] == f for n in ('REAL', 'BARE')}}
    hc = hashlib.md5(); [hc.update(np.ascontiguousarray(c[2][n][2]).tobytes() + repr((n, c[0], c[2][n][0], c[2][n][1])).encode()) for c in C for n in c[2]]; hc = hc.hexdigest(); rows = a.out[:-5] + '_rows'; os.makedirs(rows, exist_ok=True); took = 600.; print('crops', hc, flush=True)
    for ri, (c, s) in enumerate(rd):
        rf = f'{rows}/{c}_s{s}.npz'; wf = A.md5f(f'{a.weights}/a3-main-{c.lower()}/out/weights/A3__R__{c}__s{s}.pt'); tag = json.dumps([hc, wf, a.device, a.limit, a.dry, torch.__version__])
        if os.path.exists(rf):
            q = np.load(rf); assert str(q['tag']) == tag, f'REFUSED: {rf} belongs to other crops, weights or device'
            for n in S:
                if n in MAIN or ri in one: S[n][ri if n in MAIN else one.index(ri)] = q[n.replace('/', '|')]
            continue
        if time.time() - t0 + took * 1.15 > a.minutes * 60: print(f'PART DONE, {len([f for f in os.listdir(rows) if f.endswith(".npz")])} of {len(rd)} readers in, nothing read', flush=True); return
        t1 = time.time()
        net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(f'{a.weights}/a3-main-{c.lower()}/out/weights/A3__R__{c}__s{s}.pt', map_location='cpu')); net = net.to(a.device).eval(); sb = {k: np.sort(px.smooth(px.infer(net, PK[k[0]].sv[k[1]], st[k[0]][k[1]], a.device))[blank[k]]) for k in blank}
        for i, (f, K, o, sc) in enumerate(C):
            for n, (k, (ys, xs), X) in o.items():
                if n not in MAIN and ri not in one: continue
                y0, y1, x0, x1 = Q.box(ys.start, xs.start); v = np.array(PK[f].sv[k][:, y0:y1, x0:x1]); u = (slice(ys.start - y0, ys.start - y0 + 160), slice(xs.start - x0, xs.start - x0 + 160)); v[(slice(None),) + u] = np.clip(np.rint(X), 0, 255).astype(np.uint8); S[n][ri if n in MAIN else one.index(ri), i] = float(px.rank_in(sb[f, k], px.smooth(px.infer(net, v, st[f][k], a.device))[u][K]).mean())
        np.savez(rf[:-4] + '.part', tag=tag, **{n.replace('/', '|'): S[n][ri if n in MAIN else one.index(ri)] for n in S if n in MAIN or ri in one}); os.replace(rf[:-4] + '.part.npz', rf); took = time.time() - t1; print(f'reader {c} s{s} done, {time.time() - t0:.0f} s', flush=True)
    assert all(np.isfinite(v).all() for v in S.values()), 'a score is missing'
    b, g, scs = np.array(b), np.array(g), np.array([c[3] for c in C]); G = {}; print('DRY, MEANS NOTHING' if a.dry else '')
    for n, ok in [('ALL', np.ones(len(b), bool))] + [(x, scs == x) for x in sorted(set(scs))]:
        if set(b[ok]) == {0, 1, 2} and len(set(g[ok])) > 4: G[n] = read({k: v[:, ok] for k, v in S.items()}, b[ok], g[ok], one); show(G[n], n + ('' if n == 'ALL' else ', printed only, decides nothing'))
    json.dump(dict(groups=G, readers=a.readers, dry=a.dry, code={x: A.md5f(f'{H}/{x}') for x in ('glass2r.py', 'glass2.py', 'glass33.py', 'paintv.py', 'diag_ct.py', 'twin33.py')}, laws={c: A.md5f(f'{a.lawdir}/LAW_{c}.json') for c in law}, twins=A.md5f(f'{a.twins}/TWINS.npz')), open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out); np.savez(a.out[:-5] + '_letters.npz', b=b, g=g, sc=scs, **{k.replace('<', ' from ').replace('/', ''): v for k, v in S.items()})
if __name__ == '__main__': main()
