"""lab learned4 ownletters.py: 0211's own known letters (lab firstink's bank of PLACE_E) as a held-back food folder, by the judge's the test page ad45fbc3 and the judge's line of 15:41:04.
  ownletters.py test                 made-up strip only, opens nothing of 0211
  ownletters.py make OUT CUTS SEED   refuses until the lead's line naming LEARNED4 and PLACE_E stands in BOARD; opens only three files of the bank (V, lab_pure, lab; fold only if the lead or the judge names it, else ownlines()), md5s of the first three as the judge names them
  ownletters.py check OUT
LABELS: ink = lab_pure's ink (argus3's strongest 2 %) | what is ink only in lab = unknown | bare = lab's bare inside the three lines (fold < 255) | everything else unknown. Closed px are 0 in all layers and unknown.
FORM: lab ink0211's (x n,17,256,256 uint8; y 0/1/255; pair; src; INFO.json), role pairs0211. Row 2i = a cut with ink, 2i+1 = its partner: a cut of the SAME line that shows no labelled ink; it is another place of the strip, not the same px without ink, for nobody has the same papyrus without its letters.
MATCHED (the judge 17:01:14): the partner's bare px and the letter's ink px differ by at most LIM grey on average in layers 13-16 AND in layers 0-2; a cut without such a partner in its line is left out, the limit is not stretched.
LETTERS: marks of lab joined within JOIN px count as one letter; every letter gets CUTS cuts, each at another offset. FOOT.npy = every strip px that shows in any cut (for the checker's mask of what the child may not read)."""
import sys, os, re, json, time, hashlib, resource, numpy as np; from scipy import ndimage as ndi
T, Z, JOIN, LIM = 256, 17, 24, 5.; BANDS = (slice(13, 17), slice(0, 3)); BANK = 'LABS/firstink/out/strips/02111_PLACE_E/bank'; PIN = dict(V='7847e0d1', lab_pure='2a574871', lab='d6345849'); LOG = 'TOOLS/prizes/BOARD'
def md5(f):
    h = hashlib.md5(); b = open(f, 'rb')
    while (c := b.read(1 << 22)): h.update(c)
    return h.hexdigest()
def allowed(log=LOG): return [l.strip()[:200] for l in open(log, errors='replace') if re.match(r"^2026-12-22 (15:4[2-9]|15:5|1[6-9]:|2[0-3]:)\S* \[the lead\] -> [^:]*LEARNED4", l) and re.search(r'LEARNED4 may open .*PLACE_E', l, re.I) and not re.search(r'may not open', l, re.I)]
def allowed_fold(log=LOG): return [l for l in open(log, errors='replace') if re.match(r"^2026-12-22 (15:5|1[6-9]:|2[0-3]:)\S* \[(the lead|the judge)\] -> [^:]*LEARNED4", l) and re.search(r'fold\.npy', l) and re.search(r'\b(yes|may open)\b', l, re.I) and not re.search(r'may not open|stays closed', l, re.I)]
def ownlines(pure, lab):
    """without fold.npy: a px counts as 'in a line' only if its row lies within 40 px of the rows of a letter whose middle is at most 400 px to the side; lines numbered from the letters' middles, top to bottom. Stricter than the bank's own lines."""
    m = lab == 1; g, n = ndi.label(ndi.binary_dilation(m, iterations=JOIN // 2), np.ones((3, 3))); g = np.where(m, g, 0); c = np.bincount(g[pure == 1].ravel(), minlength=n + 1); B = [(s, i) for i, s in enumerate(ndi.find_objects(g), 1) if s and c[i] >= 300]; out = np.full(lab.shape, 255, np.uint8); mid = np.array([(s[0].start + s[0].stop) / 2 for s, _ in B]); o = np.argsort(mid); num = {}; k = 0
    for a, j in enumerate(o):          # a new line where the next middle lies more than 90 px lower than the one before
        if a and mid[j] - mid[o[a - 1]] > 90: k += 1
        num[j] = k
    for j in o: s = B[j][0]; x = (s[1].start + s[1].stop) // 2; q = out[max(0, s[0].start - 40):s[0].stop + 40, max(0, x - 400):x + 400]; q[q == 255] = num[j]
    return out
def closed(V):
    """the bank fills closed px with one value a layer; such a column (17 equal fills) is closed. The fill is the commonest column."""
    c = V.reshape(Z, -1).T; u, n = np.unique(np.ascontiguousarray(c).view([('', V.dtype)] * Z).ravel(), return_counts=True); k = int(n.argmax()); f = np.array(list(u[k]), V.dtype); share = n[k] / n.sum(); return (V == f[:, None, None]).all(0), f, float(share)
def labels(pure, lab, fold, shut):
    assert ((pure == 1) <= (lab == 1)).all(), 'pure ink that lab does not call ink'; y = np.full(lab.shape, 255, np.uint8); y[(lab == 0) & (fold < 255)] = 0; y[(lab == 1)] = 255; y[(pure == 1)] = 1; y[shut] = 255; return y
def letters(lab, y):
    """marks joined within JOIN px = one letter; only those that keep 300 px of pure ink"""
    m = lab == 1; near = ndi.binary_dilation(m, iterations=JOIN // 2) if m.any() else m; g, n = ndi.label(near, np.ones((3, 3))); g = np.where(m, g, 0); c = np.bincount(g[y == 1].ravel(), minlength=n + 1); return g, [i for i in range(1, n + 1) if c[i] >= 300]
def cut(V, y, a, b): return V[:, a:a + T, b:b + T].copy(), y[a:a + T, b:b + T].copy()
def draw(V, y, g, ids, fold, cuts, rng):
    H, W = y.shape; assert H >= T and W >= T; ink = y == 1; allink = g > 0; S = np.pad(allink.cumsum(0).cumsum(1).astype(np.int64), ((1, 0), (1, 0))); B = np.pad((y == 0).cumsum(0).cumsum(1).astype(np.int64), ((1, 0), (1, 0))); box = lambda Q: Q[T:, T:] - Q[:-T, T:] - Q[T:, :-T] + Q[:-T, :-T]; nob, bar = box(S), box(B); out, drop = [], []
    for i in ids:
        q = g == i; ys, xs = np.nonzero(q & ink); line = int(np.bincount(fold[ys, xs]).argmax()); seen = []; cy, cx = np.median(ys), np.median(xs); r0 = max(0, int(cy) - T + 40), min(H - T, int(cy) - 40); r1 = max(0, int(cx) - T + 40), min(W - T, int(cx) - 40)
        if r0[0] > r0[1] or r1[0] > r1[1]: r0 = (min(max(int(cy) - T // 2, 0), H - T),) * 2 if r0[0] > r0[1] else r0; r1 = (min(max(int(cx) - T // 2, 0), W - T),) * 2 if r1[0] > r1[1] else r1
        for _ in range(cuts * 60):
            if len(seen) == cuts: break
            a, b = int(rng.integers(r0[0], r0[1] + 1)), int(rng.integers(r1[0], r1[1] + 1))
            if (y[a:a + T, b:b + T] == 1).sum() >= 300 and (y[a:a + T, b:b + T] == 0).mean() >= .10 and all(max(abs(a - c), abs(b - d)) >= 12 for c, d in seen): seen.append((a, b))
        if len(seen) < 2: drop.append(i); continue
        out += [(i, line, a, b) for a, b in seen]
    bare = {}
    for line in sorted({l for _, l, _, _ in out}):
        rows = np.nonzero((fold == line).any(1))[0]; ok = np.zeros(nob.shape, bool); a0, a1 = max(0, rows.min() - T // 2), min(H - T, max(rows.max() - T // 2, 0)); ok[a0:a1 + 1] = True; own = (y == 0) & (fold == line); mine = box(np.pad(own.cumsum(0).cumsum(1).astype(np.int64), ((1, 0), (1, 0)))); c = ok & (bar >= .15 * T * T) & (mine >= .75 * bar);          # at least three quarters of a partner's bare px in the letter's own line
        clean = c & (nob == 0); how = 'no ink in it' if clean.sum() >= 200 else 'its ink is unknown'; bare[line] = np.argwhere(clean if clean.sum() >= 200 else c), how; assert len(bare[line][0]), ('no bare cut in line', line)
    return out, drop, bare
def build(V, pure, lab, fold, cuts, rng):
    shut, fill, share = closed(V); y = labels(pure, lab, fold, shut); g, ids = letters(lab, y); V = V.copy(); V[:, ~shut] = np.maximum(V[:, ~shut], 1); V[:, shut] = 0; C, drop, bare = draw(V, y, g, ids, fold, cuts, rng); foot = np.zeros(y.shape, bool); X, Y, src, let = [], [], [], []
    M = [V[q].astype(np.float32).mean(0) for q in BANDS]; b0 = y == 0; I = lambda q: np.pad(q.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))); num = I(b0); left = {}; dif = []
    val = {}
    for l, (q, _) in bare.items():
        u, v = q[:, 0], q[:, 1]; bx = lambda S: S[u + T, v + T] - S[u, v + T] - S[u + T, v] + S[u, v]; n = bx(num); val[l] = np.stack([bx(I(m * b0)) / n for m in M], 1)
    for i, l, a, b in C:
        q, how = bare[l]; x0, y0 = cut(V, y, a, b); me = np.array([m[a:a + T, b:b + T][y0 == 1].mean() for m in M]); e = np.abs(val[l] - me).max(1); fit = np.flatnonzero(e <= LIM)
        if not len(fit): left[i] = left.get(i, 0) + 1; continue
        z = int(fit[rng.integers(len(fit))]); c, d = (int(v) for v in q[z]); dif.append(val[l][z] - me); x1, y1 = cut(V, y, c, d); y1[y1 == 1] = 255; X += [x0, x1]; Y += [y0, y1]; src += [f'PLACE_E|{a}|{b}', f'PLACE_E|{c}|{d}']; w = np.unique(g[a:a + T, b:b + T][y0 == 1]); let.append((i, l, a, b, c, d, int((y0 == 1).sum()), len(w)))
        for u, v in ((a, b), (c, d)): foot[u:u + T, v:v + T] |= ~shut[u:u + T, v:v + T]
    return np.stack(X), np.stack(Y), np.array(src), np.array(let), foot, dict(letters_found=len(ids), cuts_drawn=len(C), letters=len({q[0] for q in let}), letters_without_partner=sorted(set(q[0] for q in C) - {q[0] for q in let}), cuts_without_partner={str(k): v for k, v in left.items()}, matched_within=LIM, partner_minus_ink=np.round(np.mean(dif, 0), 2).tolist(), dropped=len(drop), closed=round(float(shut.mean()), 4), fill=fill.tolist(), bare_cuts={str(k): v[1] for k, v in bare.items()}, ink_px=int((y == 1).sum()), unknown_ink_px=int(((lab == 1) & (y != 1)).sum()), marks_too_small=int(len([1 for q in np.bincount(g.ravel())[1:] if q]) - len(ids)), bare_px=int((y == 0).sum())), y
def showings(let, steps_share=(.75, .25)):
    """how often a letter is shown per 1,000 trainer steps at weight w: K crops a step = .75 (lesson2.py, every second step), times w, divided over the cuts, times the cuts a letter shows in"""
    n = len(let); return n, float(let[:, 7].mean())
def write(out, X, Y, src, let, foot, J, seed, argv):
    os.makedirs(out + '.part'); o = out + '.part'; np.save(o + '/x.npy', X); np.save(o + '/y.npy', Y); np.save(o + '/pair.npy', np.array([v for i in range(len(X) // 2) for v in (2 * i + 1, -1)], np.int32)); np.save(o + '/src.npy', src); np.save(o + '/letters.npy', let); np.save(o + '/FOOT.npy', foot); n, m = showings(let)
    json.dump(dict(name=os.path.basename(out), what="0211's own known letters (PLACE_E's three published lines), outlined by a model (argus3's strongest 2 %; about two thirds of such outlines lie on real ink)", hold='IN NO LIST before the judge\'s line that the first reading is filed', rule='the test page ad45fbc3', role='pairs0211', partner='another place of the same line, not the same px', x_md5=md5(o + '/x.npy'), y_md5=md5(o + '/y.npy'), foot_md5=md5(o + '/FOOT.npy'), donors=['PHerc 0211 PLACE_E'], grounds=['PHerc 0211 PLACE_E'], pairs=n, letters_in_a_cut=round(m, 2), **J, seed=[972320, int(seed)], argv=argv, code=md5(os.path.abspath(__file__)), numpy=np.__version__, python=sys.version.split()[0]), open(o + '/INFO.json', 'w'), indent=1); os.rename(o, out)
def make(out, cuts, seed):
    a = allowed(); assert a, "the lead's line is missing: LEARNED4 may open PLACE_E's bank"; print('by', a[-1]); assert not os.path.exists(out)
    for k, v in PIN.items(): assert md5(f'{BANK}/{k}.npy')[:8] == v, (k, 'is not the file the judge names')
    V, pure, lab = (np.load(f'{BANK}/{k}.npy') for k in ('V', 'lab_pure', 'lab')); af = allowed_fold(); fold = np.load(BANK + '/fold.npy') if af else ownlines(pure, lab); print('lines from', 'fold.npy' if af else 'the letters themselves'); assert V.dtype == np.uint8 and V.shape[0] == Z and V.shape[1:] == pure.shape == lab.shape == fold.shape; r = np.random.default_rng([972320, int(seed)]); X, Y, src, let, foot, J, y = build(V, pure, lab, fold, int(cuts), r); write(out, X, Y, src, let, foot, dict(J, lines='fold.npy ' + md5(BANK + '/fold.npy') if af else 'from the letters themselves (ownlines), fold.npy not opened', bank={k: v for k, v in PIN.items()}), seed, sys.argv[1:]); print(len(let), 'pairs', {k: v for k, v in J.items() if k != 'fill'}, f'letters in a cut {let[:, 7].mean():.2f}, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')
def check(out, src_=None):
    I = json.load(open(out + '/INFO.json')); X, Y, P, S, L, F = (np.load(f'{out}/{k}.npy', mmap_mode='r' if k in 'xy' else None) for k in ('x', 'y', 'pair', 'src', 'letters', 'FOOT')); ok = []; say = lambda n, v: (ok.append(bool(v)), print('PASS' if v else 'FAIL', n))
    if src_ is None: assert allowed(); V, pure, lab = (np.load(f'{BANK}/{k}.npy') for k in ('V', 'lab_pure', 'lab')); fold = np.load(BANK + '/fold.npy') if I['lines'].startswith('fold.npy') and allowed_fold() else ownlines(pure, lab)
    else: V, pure, lab, fold = src_
    say('md5s as in INFO', md5(out + '/x.npy') == I['x_md5'] and md5(out + '/y.npy') == I['y_md5'] and md5(out + '/FOOT.npy') == I['foot_md5']); say('form', X.shape[1:] == (Z, T, T) and X.dtype == Y.dtype == np.uint8 and Y.shape == (len(X), T, T) and len(X) <= 1500 and P.tolist() == [v for i in range(len(X) // 2) for v in (2 * i + 1, -1)]); bad = np.zeros(9, int); last = None; foot = np.zeros_like(F)
    for i in range(len(X)):
        x, y = np.asarray(X[i]), np.asarray(Y[i]); a, b = map(int, str(S[i]).split('|')[1:]); s = (slice(a, a + T), slice(b, b + T)); z = (x == 0).all(0); foot[s] |= ~z; bad[0] += (x[:, ~z] != np.maximum(V[(slice(None),) + s][:, ~z], 1)).any(); bad[1] += (y[z] != 255).any(); bad[2] += ((x == 0).any(0) & ~z).any()
        bad[3] += ((y == 1) & (pure[s] != 1)).any(); bad[4] += ((y == 0) & ((lab[s] != 0) | (fold[s] == 255))).any(); bad[5] += (y == 1).any() != (i % 2 == 0); bad[6] += (y == 0).mean() < (.10 if i % 2 == 0 else .15); ink_ = i % 2 == 0; v_ = np.array([x[q].astype(np.float32).mean(0)[y == (1 if ink_ else 0)].mean() for q in BANDS]); bad[8] += (not ink_) and np.abs(v_ - last).max() > LIM + .01; last = v_ if ink_ else last; bad[7] += i % 2 and (fold[s][y == 0] != L[i // 2, 1]).mean() > .5
    for n, v in zip(("grey is the bank's own", 'closed px teach nothing', 'no px missing in single layers', "ink only where argus3's strongest 2 % lie", 'bare only where lab says bare, inside the lines', 'ink in every first row, none in its partner', 'enough bare papyrus in every cut', 'the partner lies mostly in the same line', f'partner and ink alike within {LIM:.0f} grey in layers 13-16 and 0-2'), bad): say(f'{n} ({v} faults)', v == 0)
    say('FOOT covers every px shown', (foot == F).all()); c = np.bincount(L[:, 0]); c = c[c > 0]; print(f'{len(c)} letters, cuts a letter {c.min()} to {c.max()}'); d = np.zeros((2, Z)); k = 0
    for i in range(0, len(X), 2):
        x, y, x1, y1 = np.asarray(X[i]).astype(np.float32), np.asarray(Y[i]), np.asarray(X[i + 1]).astype(np.float32), np.asarray(Y[i + 1]); d[0] += x[:, y == 1].mean(1); d[1] += x1[:, y1 == 0].mean(1); k += 1
    print('mean grey by layer: ink', (d[0] / k).round(1).tolist(), '| bare partner', (d[1] / k).round(1).tolist()); print(sum(ok), 'of', len(ok)); return all(ok)
def strip(r, H=900, W=3000):
    dark = 30 * np.sin(np.arange(W) / 260.)[None, None] * np.r_[np.full(3, .5), np.zeros(10), np.ones(4)][:, None, None]          # papyrus darker below and above the sheet in some places, as in PLACE_E
    V = np.clip(110 + dark + 14 * ndi.gaussian_filter(r.standard_normal((Z, H, W)).astype(np.float32), (1, 2, 2)) * 8, 1, 250); P = np.ones((H, W), bool); P[:, 1400:1460] = False; P[:60] = False; P[500:640, 2500:2700] = False; fold = np.full((H, W), 255, np.uint8)
    for k in range(3): fold[90 + 260 * k:310 + 260 * k] = k
    lab = np.full((H, W), 255, np.uint8); lab[(r.random((H, W)) < 2) & (ndi.gaussian_filter(r.standard_normal((H, W)), 9) < .02)] = 0; pure = lab.copy(); n = 0
    for k in range(3):
        for x in range(120, W - 200, 420):
            a, b = 120 + 260 * k, x + int(r.integers(0, 60)); s = np.zeros((H, W), bool); s[a:a + 150, b:b + 26] = True; s[a + 60:a + 86, b:b + 90] = True
            if n % 4 == 3: s[a + 70:a + 80, b:b + 26] = False          # one letter in four falls into two marks
            core = ndi.binary_erosion(s, iterations=6); s &= P; core &= P; V[4:9, s] += 9; lab[s] = 1; pure[s] = 255; pure[core] = 1; n += 1
    lab[~P] = 255; pure[~P] = 255; V = np.rint(np.clip(V, 0, 255)).astype(np.uint8); fill = np.array([np.median(v[P][::7]) for v in V]).round().astype(np.uint8); V[:, ~P] = fill[:, None]; return V, pure, lab, fold, P, n
def test():
    import tempfile; ok = []; say = lambda n, v: (ok.append(bool(v)), print('PASS' if v else 'FAIL', n, flush=True)); V, pure, lab, fold, P, n = strip(np.random.default_rng(3)); shut, f, share = closed(V); say(f'closed px found from the fill alone ({share:.1%}, {int((shut != ~P).sum())} px wrong)', (shut == ~P).all())
    with tempfile.TemporaryDirectory() as t:
        X, Y, src, let, foot, J, y = build(V, pure, lab, fold, 6, np.random.default_rng([972320, 1])); write(t + '/a', X, Y, src, let, foot, J, 1, ['test']); say(f"{J['letters_found']} letters found of {n} made; {J['letters']} have a partner, {len(J['letters_without_partner'])} have none, {J['dropped']} had no cut; {len(let)} pairs of {J['cuts_drawn']} cuts", .8 * n <= J['letters_found'] <= n and J['letters'] + len(J['letters_without_partner']) + J['dropped'] == J['letters_found'] and len(let) + sum(J['cuts_without_partner'].values()) == J['cuts_drawn'] and J['letters'] >= 3); say('its own check', check(t + '/a', (V, pure, lab, fold)))
        B = build(V, pure, lab, fold, 6, np.random.default_rng([972320, 1])); d = np.array([[X[i][q].astype(float).mean(0)[Y[i] == (i % 2 == 0)].mean() for q in BANDS] for i in range(len(X))]); say(f'dark places: partner against ink, largest gap {np.abs(d[0::2] - d[1::2]).max():.1f} grey, while the letters among themselves spread by {np.ptp(d[0::2, 0]):.0f}', np.abs(d[0::2] - d[1::2]).max() <= LIM + .01 and np.ptp(d[0::2, 0]) > 15); say('same seed, same folder', np.array_equal(B[0], X) and np.array_equal(B[1], Y)); Y2 = np.load(t + '/a/y.npy'); Y2[0][(Y2[0] == 255)] = 1; np.save(t + '/a/y.npy', Y2); I = json.load(open(t + '/a/INFO.json')); I['y_md5'] = md5(t + '/a/y.npy'); json.dump(I, open(t + '/a/INFO.json', 'w')); print('(a planted fault: unknown px called ink)'); say('the check finds it', not check(t + '/a', (V, pure, lab, fold)))
        fo = ownlines(pure, lab); ins = (fo < 255) & (fold < 255); say(f'lines from the letters alone: {len(np.unique(fo)) - 1} of 3 found, {(fo[ins] == fold[ins]).mean():.1%} of their px in the right one', len(np.unique(fo)) == 4 and (fo[ins] == fold[ins]).mean() > .9); q = build(V, pure, lab, fo, 6, np.random.default_rng([972320, 1])); write(t + '/b', *q[:5], q[5], 1, ['test']); say(f'a folder without fold.npy: {len(q[3])} pairs', check(t + '/b', (V, pure, lab, fo)))
        open(t + '/log', 'w').write("2026-12-22 15:50:00 [the lead] -> lab learned4: LEARNED4 may open PLACE_E\n2026-12-22 15:42:31 [lab learned4] -> the lead: PLEASE SAY: 'LEARNED4 may open lab firstink's bank of PLACE_E'\n2026-12-22 15:51:00 [the lead] -> lab learned4: LEARNED4 may not open PLACE_E\n"); a = allowed(t + '/log'); open(t + '/log', 'a').write("2026-12-22 15:52:00 [the lead] -> lab learned4, the judge: YES, LEARNED4 MAY OPEN lab firstink's BANK OF PLACE_E (V.npy) FOR THIS FOLDER\n"); say("only the lead's own yes opens the bank, not the deputy's, not my question, not a no", not a and len(allowed(t + '/log')) == 1)
    print(sum(ok), 'of', len(ok), 'tests,', f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(test=test, make=make, check=lambda o: sys.exit(0 if check(o) else 1))[sys.argv[1]](*sys.argv[2:])
