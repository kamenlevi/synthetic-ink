"""twins.py (lab mark, the test page part B with amendment 1): is it the AVERAGES of real ink's pattern or its FORM that the winner's net answers to? PHerc 0139, windings it never learned.
  twins.py pick            chooses the places (look and say split by winding, one place a window) -> PLACES.json
  twins.py cut look|say    stacks of every arm -> CUT_<set>.npz
  twins.py read look|say   the net, processor, one place after the other, resumable -> ANS_<set>.npz
  twins.py card look|say   the same on the card, inside a granted turn -> CARD_<set>.npz
  twins.py word look|say   the count of the rule
  twins.py test            the pieces' own tests (no net)"""
import os, sys, json, time; os.environ['OMP_NUM_THREADS'] = '1'; os.environ.setdefault('MallocLargeCache', '0'); sys.dont_write_bytecode = True
sys.path[:0] = ['LABS/inkphysics/code']; import numpy as np, cv2; cv2.setNumThreads(1)
H = os.path.dirname(os.path.abspath(__file__)); A, L, T = 'DISK/Prizes/atra9', 'DISK/Prizes/OURREADER_W/labels', 'DISK/Prizes/faint'; N = 128; U = np.arange(-2., 4.); K = len(U); SLOW = 5.
ARMS = ('real', 'bare', 'I', 'B', 'BS', 'FI', 'FH', 'FL', 'FO', 'FN', 'out', 'ii', 'SI', 'SB', 'spoilt', 'flip', 'I2', 'MB', 'MI'); g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
edt = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
def face(V):
    import ink; f = ink.face(V.astype(np.float32)); ok = np.isfinite(f).astype(np.float32); s = g(np.where(ok > 0, f, 0).astype(np.float32), 4.) / (g(ok, 4.) + 1e-3); return np.where(ok > 0, f, s).astype(np.float32), ok > 0
def sheet(V, f):
    """greys on surfaces parallel to the written face: [K, y, x], depths U in px below it"""
    X = V.astype(np.float32); y, x = np.indices(f.shape); o = []
    for u in U: z = np.clip(f - u, 0, len(V) - 1.001); k = z.astype(int); a = z - k; o.append(X[k, y, x] * (1 - a) + X[k + 1, y, x] * a)
    return np.stack(o).astype(np.float32)
def split(P): s = np.stack([g(p, SLOW) for p in P]); return s, P - s
FY, FX = np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None]; FR = np.hypot(FY, FX); CUTS, SEC = {'8': ((12, 6, 3.5), 2), '12': ((16, 11, 7.5, 5, 3.5), 2), '27': ((24, 16, 11, 8, 6, 4.5, 3.4, 2.6), 3)}[os.environ.get('BINS', '12')]; RING = np.digitize(FR, 1 / np.array(CUTS)); SECT = np.minimum((np.arctan2(np.abs(FX), np.abs(FY)) / (np.pi / 2) * SEC).astype(int), SEC - 1); BIN = RING * SEC + SECT; NB = (len(CUTS) + 1) * SEC
def spectrum(fine, m):
    """links between depths by wave and direction, [NB, K, K], from the px of mask m (soft)"""
    w = m.astype(np.float32); e = float((w * w).sum()); c = (fine * w).sum((1, 2)) / w.sum(); q = np.fft.rfft2((fine - c[:, None, None]) * w); return np.stack([(lambda z: (z @ z.conj().T).real / z.shape[1] / e)(q[:, BIN == b]) for b in range(NB)])
def root(C, p): v, E = np.linalg.eigh((C + C.T) / 2); v = np.maximum(v, max(v.max(), 1e-9) * 1e-7); return (E * v ** p) @ E.T
def dress(fine, C0, C1):
    """the pattern keeps its form as far as it can, its averages turn from C0 into C1 (least change)"""
    q = np.fft.rfft2(fine); o = np.zeros_like(q); C0, C1 = (C + 1e-2 * np.trace(C, axis1=1, axis2=2)[:, None, None] / K * np.eye(K) for C in (C0, C1))          # one floor, the same way for both
    for b in range(NB): a, i = root(C0[b], .5), root(C0[b], -.5); o[:, BIN == b] = i @ root(a @ C1[b] @ a, .5) @ i @ q[:, BIN == b]
    return np.fft.irfft2(o, s=(N, N)).astype(np.float32)
def noise(C, seed):
    q = np.fft.rfft2(np.random.default_rng(seed).standard_normal((K, N, N))) ; o = np.zeros_like(q)
    for b in range(NB): o[:, BIN == b] = root(C[b], .5) @ q[:, BIN == b]
    return np.fft.irfft2(o, s=(N, N)).astype(np.float32)
def lay(V, f, P, m):
    """P [K, y, x] laid into V between 2 px outside and 2.5 px inside the face, inside the soft mask m: only P less V's own skin is added, so V's own skin laid back changes nothing"""
    P = P - sheet(V, f); l = np.arange(len(V), dtype=np.float32)[:, None, None]; u = f[None] - l; z = np.clip(u - U[0], 0, K - 1.001); k = z.astype(int); a = z - k; y, x = np.indices(f.shape); B = P[k, y[None], x[None]] * (1 - a) + P[k + 1, y[None], x[None]] * a; w = 1 / (1 + np.exp(-(u + 2.) / .25)) / (1 + np.exp((u - 2.5) / .25)) * m[None]; X = V.astype(np.float32); return np.where(V > 0, np.clip(np.rint(X + B * w), 1, 255), 0).astype(np.uint8)
def mix(P, Q, m):
    """half P, half Q, the fine part brought back to its full strength depth by depth"""
    (ps, pf), (qs, qf) = split(P), split(Q); h = (pf + qf) / 2; e = lambda x: np.sqrt((x[:, m] ** 2).mean(1)); return (ps + qs) / 2 + h * (np.sqrt((e(pf) ** 2 + e(qf) ** 2) / 2) / np.maximum(e(h), 1e-3))[:, None, None]
def soft(m): return g(m.astype(np.float32), 2.)
def level(P, m): w = m.astype(np.float32); return (P * w).sum((1, 2)) / w.sum()
LOOK, SAY = (23, 34, 37, 49, 53), (24, 36, 38, 47, 51)          # windings; 46 is learned and out
def pick():
    r = np.random.default_rng(139); S = json.load(open(f'{H}/SEGS139.json')); wind = lambda s: int(S[s].split('-w')[1][:3]) if '-w' in S[s] else 0; out = {'look': [], 'say': []}; why = dict(size=0, ink_crop=0, bare_fields=0, no_data=0, no_face=0)
    for f, p in (('r1', 'y139a'), ('r3_y139b', 'y139b'), ('r3_y139c', 'y139c')):
        z = np.load(f'{T}/{f}_m.npz'); m, w, y, x, kind = (z[k] for k in 'm w y x kind'.split()); names = json.load(open(f'{A}/{p}/names.json')); lab = np.load(f'{L}/{p}_b.npy', mmap_mode='r'); v = np.load(f'{A}/{p}/v.npy', mmap_mode='r'); by = {}
        for i in r.permutation(np.flatnonzero(kind == 1)): by.setdefault(int(w[i]), []).append(int(i))
        for W, rows in by.items():
            n = wind(names[W]['seg']); s = 'look' if n in LOOK else 'say' if n in SAY else None
            if s is None or (p == 'y139a' and W in (98, 104)): continue
            rows = [i for i in rows if 1500 < (m[i] == 1).sum() < 7000]; why['size'] += not rows
            if not rows: continue
            B = np.asarray(lab[W]); V = np.asarray(v[W][:16]); I0, I1 = (np.pad((B == k).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for k in (0, 1)); e = np.arange(0, 897, 8); aa, cc = np.meshgrid(e, e, indexing='ij'); box = lambda Q, q: Q[aa + N - q, cc + N - q] - Q[aa + q, cc + N - q] - Q[aa + N - q, cc + q] + Q[aa + q, cc + q]; good = (box(I0, 8) > .8 * (N - 16) ** 2) & (box(I1, 8) == 0); aa, cc = aa[good], cc[good]; last = 'ink_crop'
            for i in rows[:3]:
                cy, cx = int(y[i]), int(x[i]); q = V[:, cy:cy + N, cx:cx + N]; mk = np.zeros((N, N), bool); mk[16:112, 16:112] = m[i] == 1; wide = edt(~mk) <= 12
                hole, fa = (q == 0).all(0).mean() > .01 or (q == 0)[:, wide].mean() > .002, face(q)[1][wide].mean(); why['no_data'] += bool(hole); why['no_face'] += bool(not hole and fa < .85)
                if hole or fa < .85: continue
                last = 'bare_fields'; o = np.argsort(np.hypot(aa - cy, cc - cx))[:80]; fine = []
                for a, c in zip(aa[o].tolist(), cc[o].tolist()):
                    if any(np.hypot(a - b[0], c - b[1]) < 48 for b in fine) or (B[a:a + N, c:c + N][wide] != 0).mean() > .01: continue
                    q = V[:, a:a + N, c:c + N]
                    if (q == 0).all(0).mean() > .01 or (q == 0)[:, wide].mean() > .002 or face(q)[1][wide].mean() < .85: continue
                    fine.append((a, c, round(float(np.hypot(a - cy, c - cx)))))
                    if len(fine) == 2: break
                if len(fine) == 2: out[s].append(dict(pack=p, w=W, seg=names[W]['seg'], wind=n, name=names[W]['name'], row=i, src=f, y=cy, x=cx, target=fine[0], bare=fine[1], px=int(mk.sum()))); last = None; break
            if last: why[last] += 1
        print(p, {k: len(q) for k, q in out.items()}, 'left out:', why, flush=True)
    for k, R in out.items(): print(k, len(R), 'places, by winding', {n: sum(q['wind'] == n for q in R) for n in (LOOK if k == 'look' else SAY)}, '; bare field at px from the ink crop, middle value', float(np.median([q['target'][2] for q in R])), flush=True)
    json.dump(out, open(f'{H}/PLACES.json', 'w'), indent=0)
def averages(name, D):
    """ink's averages from ALL clear marks of the set's windings (lab faint's crops), bare papyrus' from the same outlines laid on the set's bare fields, each outline on two; and the check bare half against bare half"""
    S = json.load(open(f'{H}/SEGS139.json')); wind = lambda s: int(S[s].split('-w')[1][:3]) if '-w' in S[s] else 0; W = LOOK if name == 'look' else SAY; I, out = [], []; whom = []
    for a, parts in (('r1', (('r1', 'y139a'),)), ('r3', (('r3_y139b', 'y139b'), ('r3_y139c', 'y139c')))):
        v = np.load(f'{T}/{a}.npz')['v']; o = 0
        for f, p in parts:
            z = np.load(f'{T}/{f}_m.npz'); m, w, kind = z['m'], z['w'], z['kind']; names = json.load(open(f'{A}/{p}/names.json'))
            for i in np.flatnonzero(kind == 1):
                n = wind(names[int(w[i])]['seg'])
                if n not in W or (p == 'y139a' and int(w[i]) in (98, 104)) or (m[i] == 1).sum() < 1000: continue
                mk = np.zeros((N, N), bool); mk[16:112, 16:112] = m[i] == 1; V = v[o + i]; f0, ok = face(V)
                if ok[mk].mean() < .85 or (V[:, mk] == 0).mean() > .002: continue
                q = soft(edt(mk) > 2); I.append(spectrum(split(sheet(V, f0))[1], q)); out.append(q); whom.append((p, int(w[i])))
            o += len(m)
        del v
    F = [[d[k]['fine'] for d in D] for k in ('tar', 'bar')]; r = np.random.default_rng(4); n = len(out); B = [np.array([spectrum(Q[(j + c * 7) % len(Q)], out[j]) for j in range(n)]) for c, Q in enumerate(F)]; I = np.array(I); CI, CB = I.mean(0), (B[0].mean(0) + B[1].mean(0)) / 2; u = np.array([hash(q) for q in whom]); g2 = np.isin(u, r.permutation(np.unique(u))[::2])
    ch = lambda A0, A1: float(np.mean([np.sqrt(((dress(d['bar']['fine'], A0, A1) - d['bar']['fine'])[:, d['m']] ** 2).mean() / (d['bar']['fine'][:, d['m']] ** 2).mean()) for d in D])); s20 = np.where((U == 0) | (U == 1), 1.2, 1.)[:, None]; pl = ch(B[1].mean(0), B[0].mean(0) * s20 * s20.T); bb, ii, bi = ch(B[1].mean(0), B[0].mean(0)), ch(I[g2].mean(0), I[~g2].mean(0)), ch(CB, CI); print(f'{name}: averages from {n} strokes in {len(np.unique(u))} windows; what changes in a bare pattern, as a share of it: bare half to other bare half {bb:.3f}, ink half to other ink half {ii:.3f}, bare to ink {bi:.3f}:', f'| PLANTED 20 % at the face {pl:.3f}', 'is seen' if pl > 1.5 * bb else 'IS NOT SEEN', flush=True)
    tr = lambda C: np.einsum('bii->b', C); print('   strength of the fine pattern, ink over bare, by waves (px; along and across):', ' '.join(f'{k}: {np.sqrt(tr(CI)[2 * i] / tr(CB)[2 * i]):.2f} {np.sqrt(tr(CI)[2 * i + 1] / tr(CB)[2 * i + 1]):.2f}' for i, k in enumerate(('over 16', '11-16', '7.5-11', '5-7.5', '3.5-5', 'under 3.5')))); lk = lambda C, k: (lambda c: c[k, k + 1] / np.sqrt(c[k, k] * c[k + 1, k + 1]))(C[4:8].sum(0)); uu, ui = np.unique(u, return_inverse=True); pick_ = [np.concatenate([np.flatnonzero(ui == j) for j in np.random.default_rng(t).integers(0, len(uu), len(uu))]) for t in range(400)]; BB = (B[0] + B[1]) / 2; D_ = lambda A0, A1, k: [np.percentile([lk(A0[q].mean(0), k) - lk(A1[q].mean(0), k) for q in pick_], (2.5, 97.5))][0]; print('   likeness of neighbouring depths, 5 to 11 px waves, ink less bare [95 % by windows]; in brackets bare less bare:', ' | '.join('%+g/%+g: %+.3f [%+.3f, %+.3f] (%+.3f)' % (U[k], U[k + 1], lk(CI, k) - lk(CB, k), *D_(I, BB, k), lk(B[0].mean(0), k) - lk(B[1].mean(0), k)) for k in range(K - 1)), flush=True); return CI, CB
def cut(name):
    P = json.load(open(f'{H}/PLACES.json'))[name]; D = []; t = time.time()
    for q in P:
        v = np.load(f'{A}/{q["pack"]}/v.npy', mmap_mode='r'); box = lambda a, c: np.asarray(v[q['w']][:16, a:a + N, c:c + N]); m = np.zeros((N, N), bool); m[16:112, 16:112] = np.load(f'{T}/{q["src"]}_m.npz')['m'][q['row']] == 1; lab = np.asarray(np.load(f'{L}/{q["pack"]}_b.npy', mmap_mode='r')[q['w']][q['y']:q['y'] + N, q['x']:q['x'] + N]); near = (lab == 0) & (edt(lab != 1) > 9); d = dict(m=m, seg='all', wind=q['wind'], near=near)
        for k, (a, c) in (('ink', (q['y'], q['x'])), ('tar', q['target'][:2]), ('bar', q['bare'][:2])): V = box(a, c); f, _ = face(V); S = sheet(V, f); s, h = split(S); d[k] = dict(V=V, f=f, S=S, slow=s, fine=h)
        D.append(d)
    CI, CB = averages(name, D); C = dict(all=(CI, CB)); rms = lambda k, sel: float(np.sqrt(np.mean([((d[k]['slow'] - level(d[k]['slow'], sel(d))[:, None, None])[2:5][:, d['m']] ** 2).mean() for d in D]))); print(f'slow waves inside the outline, spread in grey, 0 to 2 px inside the face: ink {rms("ink", lambda d: d["m"]):.1f}, bare papyrus {rms("tar", lambda d: d["m"]):.1f} and {rms("bar", lambda d: d["m"]):.1f}; mean grey of ink less its near papyrus {np.mean([(level(d["ink"]["S"], d["m"]) - level(d["ink"]["S"], d["near"] if d["near"].sum() > 600 else ~d["m"]))[2:5].mean() for d in D]):+.1f}, same outlines on bare {np.mean([(level(d["tar"]["S"], d["m"]) - level(d["tar"]["S"], ~d["m"]))[2:5].mean() for d in D]):+.1f}', flush=True)
    X, M = [], []
    for i, d in enumerate(D):
        CI, CB = C[d['seg']]; m = d['m']; w = soft(m); I, t0, B = d['ink'], d['tar'], d['bar']; j = next((k for same in (True, False) for s in range(1, len(D)) for k in [(i + s) % len(D)] if not same or D[k]['wind'] == d['wind'])); O = D[j]; one = np.ones((N, N)); lb = level(B['S'], one)[:, None, None]; near = d['near'] if d['near'].sum() > 600 else ~m; li = level(I['S'], near)[:, None, None]; lt = level(t0['S'], one)[:, None, None]
        si, sb = I['slow'] - li, B['slow'] - lb; put = lambda P: lay(t0['V'], t0['f'], lt + P, w); home = lambda P, k=w: lay(I['V'], I['f'], P, k)
        no = O['near'] if O['near'].sum() > 600 else ~O['m']; oi = O['ink']['S'] - level(O['ink']['S'], no)[:, None, None]; w2 = O['m']; e = oi.copy()       # another stroke of the segment, moved so that it covers this outline as well as it can; px it doesn't cover stay
        best = max(((np.roll(w2, (a, c), (0, 1)) & m).sum(), a, c) for a in range(-48, 49, 8) for c in range(-48, 49, 8)); e = np.roll(oi, best[1:], (1, 2)); cover = np.roll(w2, best[1:], (0, 1)) & m
        ring = (edt(~m) > 3) & (lab_ok := d['near']); dist = edt(~m); order = np.sort(dist[ring]); lim = order[min(len(order) - 1, int(m.sum()))] if ring.any() else 0; ring &= dist <= lim
        low = lambda Q: np.fft.irfft2(np.fft.rfft2(Q) / (1 + (FR * 8) ** 8), s=(N, N)).astype(np.float32); out5 = (U < .5).astype(np.float32)[:, None, None]
        a = dict(real=I['V'], bare=t0['V'], I=put(si + I['fine']), B=put(sb + B['fine']), BS=put(si + B['fine']), FI=put(sb + I['fine']), FH=put(sb + low(B['fine']) + I['fine'] - low(I['fine'])), FL=put(sb + low(I['fine']) + B['fine'] - low(B['fine'])), FO=put(sb + I['fine'] * out5 + B['fine'] * (1 - out5)), FN=put(sb + I['fine'] * (1 - out5) + B['fine'] * out5), out=home(li + sb + B['fine']), ii=home(li + e, soft(cover)), SI=put(si + noise(CI, 1000 + i)), SB=put(sb + noise(CB, 2000 + i)), spoilt=home(I['slow'] + noise(CB, 3000 + i), soft(ring)), flip=home(I['slow'] - I['fine']), I2=lay(t0['V'], t0['f'], lt + e, soft(cover)), MB=put(mix(I['S'] - li, t0['S'] - lt, m)), MI=lay(t0['V'], t0['f'], lt + mix(I['S'] - li, e, cover), soft(cover))); X.append(np.stack([a[k] for k in ARMS])); M.append(np.stack([m, cover, ring]))
    np.savez(f'{H}/CUT_{name}.tmp.npz', X=np.array(X), M=np.array(M), arms=np.array(ARMS), scroll='PHerc 0139'); os.replace(f'{H}/CUT_{name}.tmp.npz', f'{H}/CUT_{name}.npz'); print(name, len(X), 'places,', len(ARMS), 'arms; another stroke covers', [round(float(k[1].sum() / k[0].sum()), 2) for k in M], f'{time.time() - t:.0f} s', flush=True)
def read(name):
    sys.path.insert(0, 'LABS/checks/work/runon/studio'); import torch, studio as SU; torch.set_num_threads(1); X = np.load(f'{H}/CUT_{name}.npz')['X']; f = f'{H}/ANS_{name}.npz'; R = np.load(f)['p'] if os.path.exists(f) else np.full(X.shape[:2] + (96, 96), np.nan, np.float32); S = SU.weights('cpu', torch.float32); t = time.process_time()
    for i in range(len(X)):
        for j in range(len(ARMS)):
            if np.isfinite(R[i, j, 0, 0]): continue
            with torch.inference_mode(): R[i, j] = SU.net(torch.from_numpy(X[i, j][None].astype(np.float32)).clamp_(0, 200).div_(255), S)[0, 16:112, 16:112].numpy()
            np.savez(f + '.tmp.npz', p=R); os.replace(f + '.tmp.npz', f)
        print(time.strftime('%T'), name, 'place', i, f'{time.process_time() - t:.0f} core s', flush=True)
    print('READ DONE', name, flush=True)
def md5(f): import hashlib; return hashlib.md5(open(f, 'rb').read()).hexdigest()
def card(name, sec='240'):
    """the same readings on the card (only inside a granted turn): 16 bit; every window once, then again in mixed order with another batch size, first one window out of every batch of the first pass (lab breakink's condition), no others, so that the card goes back sooner; every batch must hold a window read twice and agree within .1 log odds, processor answers too if they are there. The answers carry the md5 of the cut they were read from."""
    sys.path.insert(0, 'LABS/checks/work/runon/studio'); import torch, studio as SU; h = md5(f'{H}/CUT_{name}.npz'); X = np.load(f'{H}/CUT_{name}.npz')['X']; n, a = X.shape[:2]; X = X.reshape(n * a, 16, N, N); f = f'{H}/ANS_{name}.npz'; old = np.load(f)['p'].reshape(n * a, 96, 96) if os.path.exists(f) else np.full((n * a, 96, 96), np.nan, np.float32); S = SU.weights('mps', torch.float16); t = time.time(); Q = np.full((2, n * a, 96, 96), np.nan, np.float32)
    for q, order, b in ((0, np.arange(n * a), 4), (1, second(n * a), 3)):
        for i in range(0, len(order), b):
            if time.time() - t > float(sec): break
            k = order[i:i + b]
            with torch.inference_mode(): Q[q, k] = SU.net(torch.from_numpy(X[k].astype(np.float32)).to('mps').clamp_(0, 200).div_(255).to(torch.float16), S)[:, 16:112, 16:112].float().cpu().numpy()
        print(f'{time.strftime("%T")} {name}: pass {q + 1}, {np.isfinite(Q[q, :, 0, 0]).sum()} of {n * a} windows, {time.time() - t:.0f} s', flush=True)
    ok, line, p = judge(Q, old); print(name + ': ' + line, flush=True)
    if not ok: print('CARD READING NOT GOOD, nothing written'); sys.exit(4)
    np.savez(f'{H}/CARD_{name}.tmp.npz', p=p.reshape(n, a, 96, 96), cut=h); os.replace(f'{H}/CARD_{name}.tmp.npz', f'{H}/CARD_{name}.npz'); print('CARD READ', name, flush=True)
def second(n): r = np.random.default_rng(11); k = np.arange(n); one = np.array([r.choice(k[i:i + 4]) for i in range(0, n, 4)]); return r.permutation(one)
def judge(Q, old):
    """two passes [2, windows, y, x], NaN where not read, and processor answers -> good?, words, answers"""
    got = np.isfinite(Q).all((2, 3)); two = got.all(0); k = np.isfinite(old).all((1, 2)) & got[0]; d = np.abs(Q[0][two] - Q[1][two]).mean((1, 2)); e = np.abs(Q[0][k] - old[k]).mean((1, 2)); top = lambda v: float(v.max()) if len(v) else 0.; ok = bool(got[0].all()) and all(two[i:i + 4].any() for i in range(0, len(two), 4)) and top(d) <= .1 and top(e) <= .1
    return ok, f'{got[0].sum()} of {len(two)} windows read, {two.sum()} of them twice, differing by {top(d):.4f} log odds at worst; {k.sum()} processor answers, worst gap {top(e):.4f}', np.where(two[:, None, None], (Q[0] + Q[1]) / 2, Q[0])
def table(name):
    Z = np.load(f'{H}/CUT_{name}.npz'); R = np.load(f'{H}/CARD_{name}.npz' if os.path.exists(f'{H}/CARD_{name}.npz') else f'{H}/ANS_{name}.npz'); assert str(R['cut']) == md5(f'{H}/CUT_{name}.npz'), 'these answers were read from another cut'; R = R['p']; ok = np.isfinite(R[:, :, 0, 0]).all(1); short = len(ARMS) - R.shape[1]; R = np.concatenate([R, np.full((len(R), short, 96, 96), np.nan, np.float32)], 1) if short else R; print(name, 'arms not read:', ARMS[len(ARMS) - short:]) if short else None; x = (json.load(open(f'{H}/EXCLUDE.json')) if os.path.exists(f'{H}/EXCLUDE.json') and not os.environ.get('MARK_ALL') else []) + os.environ.get('MARK_SKIP', '').split(','); q = json.load(open(f'{H}/PLACES.json'))[name]; ok &= np.array([p['name'] not in x for p in q]); print(name, 'left out by EXCLUDE.json:', [p['name'] for p in q if p['name'] in x]); s = np.s_[16:112, 16:112]; o = np.full((2, len(R), len(ARMS)), np.nan)
    for i in np.flatnonzero(ok): m, cover, _ = (q[s] for q in Z['M'][i]); core = edt(m) > 2; o[0, i] = [R[i, j][core].mean() for j in range(len(ARMS))]; o[1, i] = [R[i, j][core & (edt(cover) > 2)].mean() if (core & (edt(cover) > 2)).sum() > 150 else np.nan for j in range(len(ARMS))]
    return o[:, ok], ok
def word(name):
    (o, oc), ok = table(name); q = {a: o[:, j] for j, a in enumerate(ARMS)}; qc = {a: oc[:, j] for j, a in enumerate(ARMS)}; q['ii'] = qc['ii'] - qc['real'] + q['real']; n = len(o); r = np.random.default_rng(7).integers(0, n, (4000, n)); mean = lambda x: (np.nanmean(x), *np.percentile(np.nanmean(x[r], 1), (1.25, 98.75))); print(f'{name}: {n} places; log odds inside the outline [97.5 % by windows]')
    for a, b, s in (('real', 'bare', 'real ink over bare papyrus'), ('I', 'B', 'G  ink piece on bare papyrus'), ('SB', 'B', 'plain noise instead of a bare piece'), ('SI', 'SB', 'noise with ink\'s averages'), ('B', 'bare', 'check: bare piece on bare'), ('ii', 'real', 'check: other ink into the stroke'), ('out', 'real', 'bare piece into the stroke'), ('spoilt', 'real', 'check: spoilt ground beside the stroke'), ('flip', 'real', 'stroke, fine waves turned over')): print('  %-42s %+.2f [%+.2f, %+.2f]' % (s, *mean(q[a] - q[b])))
    G = q['I'] - q['B']; seg = np.array([p['wind'] for p in json.load(open(f'{H}/PLACES.json'))[name]])[ok]; PART = (('slow part', 'BS', 'B'), ('fine part', 'FI', 'B'), ('  waves under 8 px', 'FH', 'B'), ('  waves 8 to 24 px', 'FL', 'B'), ('  outside to +.5 px', 'FO', 'B'), ('  +.5 to 2.5 px in', 'FN', 'B'), ('noise, ink averages', 'SI', 'SB')); S = {}
    for k, a, b in PART:
        d = q[a] - q[b]; den = G[r].mean(1); S[k] = (d.mean() / G.mean(), *np.percentile(d[r].mean(1) / np.where(np.abs(den) < .05, np.nan, den), (1.25, 98.75))); each = {int(u): d[seg != u].mean() / G[seg != u].mean() for u in np.unique(seg)}; print('  share of G, %-20s %.2f [%.2f, %.2f] | without winding' % (k, *S[k]), ', '.join(f'{u}: {v:.2f} ({(seg == u).sum()} places)' for u, v in each.items())); S[k] += (len({v > .5 for v in each.values()}) == 1,)
    rat = lambda a, b: (np.nanmean(a) / np.nanmean(b), *np.percentile(np.nanmean(a[r], 1) / np.nanmean(b[r], 1), (1.25, 98.75))); mb, mi = rat(q['MB'] - q['B'], G), rat(qc['MI'] - qc['B'], (qc['I'] + qc['I2']) / 2 - qc['B']); print('  HALF INK, HALF BARE: share of G %.2f [%.2f, %.2f] | HALF INK, HALF OTHER INK: share of their mean %.2f [%.2f, %.2f] (%d places) | the other ink alone %+.2f, the ink piece on the same px %+.2f' % (*mb, *mi, np.isfinite(qc['MI']).sum(), np.nanmean(qc['I2'] - qc['B']), np.nanmean(qc['I'] - qc['B']))); print('  WORD ON THE DOSE:', 'ARMS NOT READ' if not np.isfinite(mb + mi).all() else 'IT IS THE DOSE' if mb[2] < .5 and mi[0] > .75 and mi[1] > mb[2] else 'MIXING ITSELF DEAFENS' if mi[2] < .75 else 'UNDECIDED'); span = (q['real'] - q['bare']).mean(); v = [np.nanmean(q['ii'] - q['real']) > -.5 * span, abs((q['B'] - q['bare']).mean()) < .3, mean(G)[1] > 0]; side = {k: 'over' if S[k][1] > .5 and S[k][3] else 'under' if S[k][2] < .5 and S[k][3] else '?' for k, _, _ in PART[:2]}; over = [k for k in side if side[k] == 'over']; w = 'NO WORD' if not all(v) else over[0].upper() + ' CARRIES IT' if len(over) == 1 and '?' not in side.values() else 'NO PART ALONE' if set(side.values()) == {'under'} else 'UNDECIDED'
    print('  checks: ink to ink', bool(v[0]), '| bare to bare', bool(v[1]), '| ink piece answers at all', bool(v[2]), '| sides', side); print('  WORD:', w, '(look: not a proof)' if name == 'look' else '')
def test():
    r = np.random.default_rng(0); bad = 0; w = np.outer(np.hanning(N), np.hanning(N)); mat = r.standard_normal((K, K)); base = np.stack([g(q.astype(np.float32), 1.2) for q in r.standard_normal((K, N, N))]) * 9; other = np.einsum('ij,jyx->iyx', mat, base).astype(np.float32) * .6
    def say(s, ok): nonlocal bad; bad += not ok; print('PASS' if ok else 'FAIL', s)
    a, b = split(base)[1], split(other)[1]; Ca, Cb = spectrum(a, w), spectrum(b, w); d = dress(a, Ca, Cb); Cd = spectrum(d, w); e = np.abs(Cd - Cb).sum() / np.abs(Cb).sum(); say(f'dressed pattern has the other averages (off by {e:.2f}; undressed {np.abs(Ca - Cb).sum() / np.abs(Cb).sum():.2f})', e < .15); say('dressing in its own averages changes nothing (%.1e)' % np.abs(dress(a, Ca, Ca) - a).max(), np.abs(dress(a, Ca, Ca) - a).max() < .05 * a.std())
    y, x = np.indices((N, N)); outs = [soft((np.abs((y - 64) * np.cos(t) + (x - 64) * np.sin(t) + 6 * np.sin(x / 9 + t)) < 14) & (np.hypot(y - 64, x - 64) < 44)) for t in np.linspace(0, 3, 12)]; bare = [split(np.stack([g(q.astype(np.float32), 1.5) for q in r.standard_normal((K, N, N))]) * 12 + g(r.standard_normal((N, N)).astype(np.float32), 4.)[None] * 90)[1] for _ in range(24)]; c1, c2 = (np.mean([spectrum(q, o) for q, o in zip(bare[i::2], outs)], 0) for i in (0, 1)); full = np.mean([spectrum(q, w) for q in bare[1::2]], 0); ch = lambda A, B: float(np.mean([np.sqrt(((dress(q, A, B) - q) ** 2).mean() / (q ** 2).mean()) for q in bare[1::2]])); a1, a2 = ch(c2, c1), ch(full, c1); say(f'bare against other bare papyrus through the same outlines: dressing changes {a1:.2f} of the pattern (through unequal windows, the old fault: {a2:.2f})', a1 < .25 and a1 < a2)
    n = noise(Cb, 1); e = np.abs(spectrum(n, w) - Cb).sum() / np.abs(Cb).sum(); say(f'noise has the averages asked for (off by {e:.2f})', e < .35); say('noise has another form (likeness %.2f)' % np.corrcoef(n.ravel(), b.ravel())[0, 1], abs(np.corrcoef(n.ravel(), b.ravel())[0, 1]) < .1)
    a_, b_ = split(base)[1], split(other)[1]; k_ = np.ones((N, N), bool); q_ = split(mix(base, other, k_))[1]; e_ = np.sqrt((q_ ** 2).mean((1, 2)) / ((a_ ** 2).mean((1, 2)) + (b_ ** 2).mean((1, 2))) * 2); say(f'half and half keeps the fine strength at every depth ({e_.min():.2f} to {e_.max():.2f})', abs(e_ - 1).max() < .12); say('half and half of a piece with itself is the piece (%.1e)' % np.abs(mix(base, base, k_) - base).max(), np.abs(mix(base, base, k_) - base).max() < .01)
    V = np.clip(90 + g(r.standard_normal((N, N)).astype(np.float32), 2)[None] * 40 - np.maximum(np.arange(16) - 9, 0)[:, None, None] * 20, 1, 255).astype(np.uint8); f = np.full((N, N), 9.5, np.float32); m = np.zeros((N, N)); m[40:80, 40:80] = 1; S = sheet(V, f); q = lay(V, f, S, soft(m)); say('laying its own skin back changes at most 1 grey: %d' % np.abs(q.astype(int) - V).max(), np.abs(q.astype(int) - V).max() <= 1); q = lay(V, f, S + 20, soft(m)); far = edt(m == 0) > 9; say('nothing changes over 9 px outside the outline', (q[:, far] == V[:, far]).all()); say('planted: 20 grey laid are found (%.1f)' % (q[9, 50:70, 50:70].astype(float) - V[9, 50:70, 50:70]).mean(), abs((q[9, 50:70, 50:70].astype(float) - V[9, 50:70, 50:70]).mean() - 20) < 3); z = r.standard_normal((2, 8, 96, 96)).astype(np.float32); z[1] = z[0] + .01; no = np.full((8, 96, 96), np.nan, np.float32); y1 = z.copy(); y1[1, [0, 1, 2, 5, 6, 7]] = np.nan; y2 = z.copy(); y2[1, 4:] = np.nan; y3 = z.copy(); y3[0, 3] = np.nan; y4 = z.copy(); y4[1, 2] += .2; y5 = no.copy(); y5[1] = z[0, 2]; got = [judge(q, o)[0] for q, o in ((z, no), (y1, no), (y2, no), (y3, no), (y4, no), (z, y5))]; o_ = second(703); say('second pass: exactly one window of every batch, mixed', len(o_) == 176 and len(set(o_ // 4)) == 176 and (np.diff(o_) < 0).any()); say('card judge: whole and one of every batch twice pass; a batch without a second reading, a window missing, a gap of .2, another processor answer are refused: %s' % got, got == [True, True, False, False, False, False]); print('TWINS TEST', 'PASS' if not bad else f'{bad} FAIL'); sys.exit(1 if bad else 0)
if __name__ == '__main__': dict(pick=pick, cut=cut, read=read, card=card, word=word, test=test)[sys.argv[1]](*sys.argv[2:])
