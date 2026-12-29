"""P2 self-checks on a tiny slice, printed (no reader, no score, nothing fitted). lab p2, 17 Dec 2026.
Items = the first N items of each cell (its first painted file, D_A3_<cell>_00000.npz), today's paint at the scroll's cap (gate4 Ink.use's strength law with t = the cap
.170 for 0139, .068 for 0814, no depth shift), laid on its own host crop as main4so Ink.crop does. Checks:
 1 strength 0 changes nothing (paint 0, and P2's knob mix 0)     2 paint only on the label's ink and its halo (M); papyrus elsewhere byte-identical
 3 the grain source never comes from the read half (donor windows in SPLIT3 train, none in test; sides disjoint; donors of each call from the asked side)
 4 deterministic for a fixed seed (and a different seed changes it)     5 end to end: placed 8-bit volume, strength (gate4 Ink.level) kept, stroke covered, time a call
 6 report-only, mechanical: at the ink's peak layer in the stroke core the finest pattern is the real grain, not the papyrus's own (correlations)
 7 overlap() against brute force and exact integer correlation     8 under_moved() against swap4's moved()
 9 dress() (fam3d-style hook, usual recipe S) against a direct apply() on the item's own host crop, on a stand-in with the painter lab Ink's attribute layout
10 same scroll (the painter lab 14:00 / 14:06): every donor laid is of the painted letter's scroll; a side below the bar (20 donors, 4 places of a scroll) gives today's paint
   (the painter lab's real Ink is not built here: its constructor reads files outside INPUTS.txt)
"""
import json, os, sys, time
FAC = 'LABS/first_painters/code/proxy4'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, f'{FAC}/next', FAC]
import numpy as np, cv2, p2grain as P2
CAP = {'PHerc0139': .170, 'PHerc0814': .068}; UNIT = 'e86df84be059ccf3b7feed08273bd655'; OK = {}
def ok(name, cond, msg): OK.setdefault(name, []).append(bool(cond)); print(f"   [{'ok' if cond else 'FAIL'}] {name}: {msg}", flush=True)
def crop(B, M, e): X = np.array(B); X[:, M] = np.clip(np.rint(X[:, M].astype(np.float64) + e), 0, 255).astype(np.uint8); return X          # = main4so Ink.crop
def corr(a, b): a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
def main(pack, split, ink, dials, root, sj, cells, n):
    import a3data as A, items3, diag_ct as DC; cg5, px, a2, run = A.frozen(); cv2.setNumThreads(1); t00 = time.time()
    assert P2.md5f(f'{dials}/unit.npy') == UNIT; q0 = DC.lean(np.load(f'{dials}/unit.npy'))[0]; sp = json.load(open(split)); v = P2.depth(q0); pk = int(np.argmax(v))
    print(f'P2 SELF-CHECK, tiny slice, {time.strftime("%Y-%m-%d %H:%M:%S")}. Code: p2grain.py {P2.md5f(HERE + "/p2grain.py")}, build_p2bank.py {P2.md5f(HERE + "/build_p2bank.py")}, selfcheck_p2.py {P2.md5f(os.path.abspath(__file__))}; split {sj} {P2.md5f(f"{root}/{sj}")}; SPLIT3 {P2.md5f(split)}; unit.npy {UNIT}')
    print('7 overlap() against brute force'); rg = np.random.default_rng(0)
    for t in range(4):
        need = np.zeros((40, 40), bool); need[rg.integers(0, 20):rg.integers(22, 40), rg.integers(0, 20):rg.integers(22, 40)] = True; need &= rg.random((40, 40)) < .6; k = rg.random((rg.integers(3, 12), rg.integers(3, 12))) < .5; h, w = k.shape; c, (oy0, ox0) = P2.overlap(need, k); good = True; best = 0
        for oy in range(-h + 1, 40):
            for ox in range(-w + 1, 40):
                s = sum(int(need[oy + y, ox + x]) for y in range(h) for x in range(w) if k[y, x] and 0 <= oy + y < 40 and 0 <= ox + x < 40); best = max(best, s); p_, q_ = oy - oy0, ox - ox0
                if 0 <= p_ < c.shape[0] and 0 <= q_ < c.shape[1]: good &= c[p_, q_] == s
                else: good &= s == 0
        ok('7 overlap', good and c.max() == best, f'case {t}: donor {h}x{w}, every placement counted right (outside the searched box the count is 0), best {best}')
    from scipy.signal import correlate2d
    for t in range(2):
        need = cv2.dilate((rg.random((160, 160)) < .004).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool); k = cv2.dilate((rg.random((60, 50)) < .01).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool); c, (oy0, ox0) = P2.overlap(need, k)
        ys, xs = np.nonzero(need); ex = correlate2d(need[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.int64), k.astype(np.int64), mode='full')
        ok('7 overlap', np.array_equal(c, ex), f'real size {t}: need {int(need.sum())} px, donor {k.shape} {int(k.sum())} px: counts == exact integer correlation')
    for c in cells.split(','):
        f = int(c[0]); D = A.Data(pack, f); P = items3.cg5.Pack(pack, f, 'train'); assert P.names == D.names; I = np.load(f'{ink}/ink_{c}/ITEMS3_{c}.npz')['items']; tr, te = set(sp['cells'][c]['train']), set(sp['cells'][c]['test'])
        PJ = json.load(open(f'{ink}/ink_{c}/A3_{c}/PAINT_A3_{c}.json')); b = f'D_A3_{c}_00000.npz'; assert P2.md5f(f'{ink}/ink_{c}/A3_{c}/{b}') == PJ['files'][b], 'painted file changed'; y = np.load(f'{ink}/ink_{c}/A3_{c}/{b}'); dd, of = y['d'], y['off']; assert int(y['first']) == 0
        Lt, Lr = P2.law(c, 'train', root, sj), P2.law(c, 'read', root, sj); S = json.load(open(f'{root}/{sj}'))['cells'][c]
        print(f'\n== {c}: bank {S["bank"]} {S["bank_md5"]}; train side {Lt["bank"].n} donors on {len(set(Lt["bank"].place.tolist()))} places, read side {Lr["bank"].n} donors on {len(set(Lr["bank"].place.tolist()))} places; items 0..{n - 1}')
        bw = set(Lt['bank'].win.tolist()) | set(Lr['bank'].win.tolist()); lsc_t = dict(zip(Lt['bank'].letter.tolist(), Lt['bank'].scroll.tolist())); lsc_r = dict(zip(Lr['bank'].letter.tolist(), Lr['bank'].scroll.tolist())); nsc = {}
        isc = [P2.scroll_of(P.names[q]) for q in I[:, 6]]
        print('   [report] same scroll: ' + '; '.join(f"side {L_['side']}: " + ', '.join(f"{q} {v['donors']} donors / {v['places']} places{'' if v['ok'] else ' -> BELOW THE BAR: today' + chr(39) + 's paint for ' + q}" for q, v in L_['scrolls'].items()) for L_ in (Lt, Lr))
              + f"; the cell's {len(I)} painted items by scroll: " + ', '.join(f'{q} {isc.count(q)}' for q in P2.SCROLLS) + '; below the bar: ' + (', '.join(f"{q} on side {L_['side']} ({isc.count(q)} items)" for L_ in (Lt, Lr) for q, v in L_['scrolls'].items() if not v['ok']) or 'none'))
        g10 = True; i = 0; r = I[i]; K, M = items3.masks(P, r); hn = P.names[r[6]]; B = np.asarray(D.V(hn)[:, r[7]:r[7] + 160, r[8]:r[8] + 160]); ef = (dd[:, of[i]:of[i + 1]] / 128.).astype(np.float32); iqr = float(px.norm_stats(D, [hn])[0][1])
        for L_, lsc in ((Lt, None), (Lr, None)):
            for q, v in L_['scrolls'].items():
                if v['ok']: _, _, ids_, _ = P2.lay(L_['bank'], K, M, np.random.default_rng([10, i]), 17, L_['bank'].sub[q]); g10 &= len(ids_) > 0 and set(L_['bank'].scroll[np.isin(L_['bank'].letter, ids_)].tolist()) == {q}
                else: g10 &= np.array_equal(P2.apply('P2', L_, B, K, M, ef, iqr, q0, np.random.default_rng([10, i]), scroll=q), ef)
        ok('10 same scroll', g10, f"item 0 laid as each scroll on each side: donors only of that scroll where the side has >= {P2.MINDON} donors and >= {P2.MINPL} places of it; today's paint returned unchanged where it has fewer")
        ok('3 source', bw <= tr and not bw & te, f'all {len(bw)} donor windows are in {c}\'s TRAINING half ({len(tr)} windows), none in the half it is read on ({len(te)} windows)')
        ok('3 source', not set(Lt['bank'].place.tolist()) & set(Lr['bank'].place.tolist()) and not set(Lt['bank'].letter.tolist()) & set(Lr['bank'].letter.tolist()), 'train and read sides share no place and no letter')
        T = []; T4 = []; lv = []; cv = []; G6 = []; ch = np.zeros(3, np.int64); import paintv as PV; assert P2.md5f(f'{FAC}/next/PAINT_LAWS.json') == '8ed3a8ce321b065876023f03bbc919a2'; LAW4 = json.load(open(f'{FAC}/next/PAINT_LAWS.json'))[c]
        for i in range(n):
            r = I[i]; K, M = items3.masks(P, r); x = dd[:, of[i]:of[i + 1]] / 128.; assert x.shape == (17, M.sum()); hn = P.names[r[6]]; B = np.asarray(D.V(hn)[:, r[7]:r[7] + 160, r[8]:r[8] + 160]); iqr = float(px.norm_stats(D, [hn])[0][1]); sc = P.w[r[3]]['sample']
            lev = lambda e: float((q0 @ e)[K[M]].mean() / iqr); e = (x * np.clip(CAP[sc] / max(lev(x), 1e-2), 0, 12)).astype(np.float32)
            z0 = P2.apply('P2', Lt, B, K, M, 0 * e, iqr, q0, np.random.default_rng([7, i]), scroll=hn); zm = P2.apply('P2', dict(Lt, mix=0.), B, K, M, e, iqr, q0, np.random.default_rng([7, i]), scroll=hn)
            if i < 3 or not (np.array_equal(crop(B, M, z0), B) and np.array_equal(zm, e)): ok('1 strength 0', np.array_equal(crop(B, M, z0), B) and np.array_equal(zm, e), f'item {i}: paint 0 -> volume byte-identical to bare papyrus; mix 0 -> paint returned unchanged')
            else: OK['1 strength 0'].append(True)
            t0 = time.perf_counter(); e2 = P2.apply('P2', Lt, B, K, M, e, iqr, q0, np.random.default_rng([7, i]), scroll=hn); T.append(time.perf_counter() - t0); t0 = time.perf_counter(); PV.apply('P4', LAW4, np.zeros((17, 160, 160), np.float32), K, M, e, iqr, q0, np.random.default_rng([7, i])); T4.append(time.perf_counter() - t0); e3 = P2.apply('P2', Lt, B, K, M, e, iqr, q0, np.random.default_rng([7, i]), scroll=hn); e4 = P2.apply('P2', Lt, B, K, M, e, iqr, q0, np.random.default_rng([8, i]), scroll=hn)
            scl = P2.scroll_of(hn); okl = Lt['scrolls'][scl]['ok']; OK.setdefault('4 deterministic', []).append(np.array_equal(e2, e3) and (not np.array_equal(e2, e4) if okl else np.array_equal(e2, e)))
            V1, V2 = crop(B, M, e), crop(B, M, e2); d = (V1 != V2).any(0); Z = (cv2.GaussianBlur(K.astype(np.float32), (0, 0), P2.SOFT) > P2.RIM) & M
            OK.setdefault('2 only label ink + halo', []).append(not (d & ~M).any() and np.array_equal(V2[:, ~M], B[:, ~M]) and not (d & ~Z).any()); ch += [(d & K).sum(), (d & ~K & M).sum(), (d & ~M).sum()]
            G, cov, ids, left = P2.lay(Lt['bank'], K, M, np.random.default_rng([7, i]), 17, Lt['bank'].sub[scl]); _, _, idr, _ = P2.lay(Lr['bank'], K, M, np.random.default_rng([9, i]), 17, Lr['bank'].sub[scl])
            if okl: OK.setdefault('10 same scroll', []).append({lsc_t[q] for q in ids} <= {scl} and {lsc_r[q] for q in idr} <= {scl}); nsc[scl] = nsc.get(scl, 0) + 1
            else: OK.setdefault('10 same scroll', []).append(np.array_equal(e2, e)); nsc[scl + ' below the bar: today\'s paint'] = nsc.get(scl + ' below the bar: today\'s paint', 0) + 1
            OK.setdefault('3 source', []).append(set(ids) <= set(Lt['bank'].letter.tolist()) and set(idr) <= set(Lr['bank'].letter.tolist()))
            l1, l2 = lev(e), lev(e2); lp1, lp2 = lev((V1.astype(np.float32) - B)[:, M]), lev((V2.astype(np.float32) - B)[:, M]); lv.append((sc, l1, l2, lp1, lp2))
            if okl: cv.append((K.sum(), left, len(ids)))
            soft = cv2.GaussianBlur(K.astype(np.float32), (0, 0), P2.SOFT) * cov; core = (soft > .99) & K
            zr = P2.ring(K)
            if okl and core.sum() >= 30: Fo, Fown = P2.band(V2.astype(np.float32), 'own')[pk][core], P2.band(V1.astype(np.float32), 'own')[pk][core]; hp = [P2.band(v.astype(np.float32), 'put')[pk] for v in (V1, V2, B)]; G6.append((corr(Fo, G[pk][core]), corr(Fo, Fown), float(Fo.std() / max(Fown.std(), 1e-6)), float(hp[1][core].std() / max(hp[0][core].std(), 1e-6)), float(hp[0][core].std() / hp[2][zr].std()), float(hp[1][core].std() / hp[2][zr].std())))
        def moved(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o      # swap4.py, word for word
        g8 = True
        for i in range(min(n, 6)):
            r = I[i]; V = D.V(P.names[r[6]]); ty, tx = int(r[7]), int(r[8]); dy, dx = (int(q) for q in np.random.default_rng([88, i]).integers(-40, 41, 2)); Bi = np.asarray(V[:, ty:ty + 160, tx:tx + 160]); Bj = P2.under_moved(V, ty, tx, dy, dx); mv_ = moved(np.ones((160, 160), bool), dy, dx, False)
            g8 &= np.array_equal(moved(Bj, dy, dx, 0)[:, mv_], Bi[:, mv_])
        ok('8 swap helper', g8, f'{min(n, 6)} items, shifts up to 40 px: under_moved() gives, in the moved letter\'s own frame, exactly the papyrus swap4\'s moved() lays its paint on')
        class Fake:      # only what dress() reads, laid out as the painter lab's Ink (main4so: w = names of column 6, M packbits; screen_le: K packbits of items3.outline; gate4: iqr by window, q0)
            def __init__(s, m): s.I = I; s.w = [P.names[q] for q in I[:, 6]]; s.K = [np.packbits(items3.outline(P, I[i])[0]) for i in range(m)]; s.M = [np.packbits(items3.outline(P, I[i])[1]) for i in range(m)]; s.iqr = {w: float(px.norm_stats(D, [w])[0][1]) for w in set(s.w[:m])}; s.q0 = q0; s.m = m; s.E = {}
            def use(s, r, mix, cm): i = int(r.integers(s.m)); return i, s.E[i], 3, .5
        fk = Fake(min(n, 6)); g9 = True; nt = 0
        for i in range(fk.m):
            K, M = items3.masks(P, I[i]); hw = P.names[I[i][6]]; x = dd[:, of[i]:of[i + 1]] / 128.; l0 = float((q0 @ x)[K[M]].mean() / float(px.norm_stats(D, [hw])[0][1])); fk.E[i] = (x * np.clip(CAP[P.w[I[i][3]]['sample']] / max(l0, 1e-2), 0, 12)).astype(np.float32)
        for side in P2.SIDES:
            fk.__dict__.pop('use', None); P2.dress(fk, D, c, side, root, sj)
            for t in range(8):
                r, r2 = np.random.default_rng([99, t]), np.random.default_rng([99, t]); i, e9, k9, f9 = fk.use(r, False, None); j = int(r2.integers(fk.m)); g = np.random.default_rng([2719, j, int(r2.bit_generator.state['state']['state'] % 2 ** 62)])
                hw = P.names[I[j][6]]; Bh = np.asarray(D.V(hw)[:, I[j][7]:I[j][7] + 160, I[j][8]:I[j][8] + 160]); K, M = items3.masks(P, I[j])
                want = P2.apply('P2', P2.law(c, side, root, sj), Bh, K, M, fk.E[j], float(px.norm_stats(D, [hw])[0][1]), q0, g, scroll=hw); nt += 1
                g9 &= i == j and (k9, f9) == (3, .5) and np.array_equal(e9, want) and np.array_equal(P2.host(D, fk, j), Bh) and not np.array_equal(e9, fk.E[j])
        fk.__dict__.pop('use', None)
        ok('9 dress hook', g9, f'{nt} draws, both sides: dress(ink, D, cell, side) gives exactly P2 on the item\'s own host crop (window of ITEMS3 column 6 at columns 7-8, = cutter.py\'s crop), its stroke and halo, the window\'s iqr, stream [2719, i, r]; i, k, f passed through; paint changed')
        lv = np.array([q[1:] for q in lv]); cv = np.array(cv); T = np.array(T) * 1e3; T4 = np.array(T4) * 1e3
        ok('1 strength 0', all(OK['1 strength 0']), f'all {n} items')
        ok('2 only label ink + halo', all(OK['2 only label ink + halo']), f'{n} items: voxels changed by P2 vs today\'s paint: in the stroke {ch[0]}, in the halo/rim (M outside the stroke) {ch[1]}, outside the painted area {ch[2]}; papyrus outside M byte-identical; every change within 3 px of the stroke')
        ok('3 source', all(OK['3 source']), f'{n} items x 2 sides: every donor letter of a call comes from the side asked (train law -> train side, read law -> read side)')
        ok('4 deterministic', all(OK['4 deterministic']), f'{n} items: same seed -> byte-identical paint; another seed -> different paint (items below the bar: today\'s paint for every seed)')
        ok('10 same scroll', all(OK['10 same scroll']), f'{n} items by their own scroll ({nsc}): every donor of both sides\' laying is of the item\'s scroll; items below the bar get today\'s paint unchanged')
        ok('5 end to end', np.abs(lv[:, 1] - lv[:, 0]).max() < 1e-4 and (cv[:, 1] == 0).all(), f'{n} items: strength (Ink.level) today {lv[:, 0].mean():.4f} -> P2 {lv[:, 1].mean():.4f}, max |change| {np.abs(lv[:, 1] - lv[:, 0]).max():.2e}; after 8-bit rounding {lv[:, 2].mean():.4f} -> {lv[:, 3].mean():.4f} (max |change| {np.abs(lv[:, 3] - lv[:, 2]).max():.4f}); stroke px without real grain {int(cv[:, 1].sum())} of {int(cv[:, 0].sum())}; donors a letter {cv[:, 2].mean():.1f} (max {int(cv[:, 2].max())}); {T.mean():.1f} ms a call (median {np.median(T):.1f}, max {T.max():.1f}) on this Mac at background priority, where PAINTERS\'s P4 (paintv.apply) takes {T4.mean():.1f} ms on the same items: P2 costs {T.mean() / T4.mean():.1f} x P4, CPU, 1 cv2 thread')
        RR = []
        for j in range(Lt['bank'].n):
            kj = Lt['bank'].k(j); cj = cv2.erode(kj.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            if cj.sum() >= 30: RR.append(float(Lt['bank'].f(j)[pk].astype(np.float32)[cj].std()))
        RR = np.array(RR)
        if G6: g = np.array(G6); print(f'   [report] 6b grain of the stroke core / grain of the bare papyrus ring 4-12 px out (layer {pk}), median (5-95 %): real letters of the train side {np.median(RR):.2f} ({np.percentile(RR, 5):.2f}-{np.percentile(RR, 95):.2f}), n {len(RR)}; today\'s paint {np.median(g[:, 4]):.2f} ({np.percentile(g[:, 4], 5):.2f}-{np.percentile(g[:, 4], 95):.2f}); P2 {np.median(g[:, 5]):.2f} ({np.percentile(g[:, 5], 5):.2f}-{np.percentile(g[:, 5], 95):.2f}), n {len(g)}. Print-only; training half only; nothing is fitted to it.')
        if G6: g = np.array(G6); print(f'   [report] 6 in place, not on top (layer {pk}, stroke core, {len(g)} items; on top would give size ~1.41 and corr with its own ~.7): corr(finest pattern after P2, real grain laid) {g[:, 0].mean():+.3f} (min {g[:, 0].min():+.3f}); corr(after P2, today\'s own) {g[:, 1].mean():+.3f} (max {g[:, 1].max():+.3f}); size after / before {g[:, 2].mean():.2f} (range {g[:, 2].min():.2f}-{g[:, 2].max():.2f}), measured with the high band {g[:, 3].mean():.2f}')
        import resource; print(f'   [report] memory: both sides loaded {(Lt["bank"].kk.nbytes + Lt["bank"].ff.nbytes + Lr["bank"].kk.nbytes + Lr["bank"].ff.nbytes) / 1e6:.0f} MB (train {(Lt["bank"].kk.nbytes + Lt["bank"].ff.nbytes) / 1e6:.0f}, read {(Lr["bank"].kk.nbytes + Lr["bank"].ff.nbytes) / 1e6:.0f}); peak RSS of this process so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
        P2._LAW.clear(); del Lt, Lr, fk, D, P
    print(f'\nSUMMARY ({time.time() - t00:.0f} s): ' + '; '.join(f"{k} {'PASS' if all(v) else 'FAIL'}" for k, v in sorted(OK.items())))
if __name__ == '__main__': main(*sys.argv[1:8], int(sys.argv[8]))
