"""lab inkspec foodcheck.py: is a batch of painted crops with bare twins sound enough to be food for our reader? No reader, no graphics card, about 5 crops a second, under 1 GB.

       p4 = papyrus and ink of Paris 4 (measure: 120 used letters of side B); without it 0139's measure
       foodcheck.py ref [p4] | test       (lab inkspec: makes REF_0139.json / tries sound crops and planted faults)
FILE.npz: host (the papyrus before), ink, bare = uint8 (n, 17, 128, 128); sd = distance to the outline in px, <= 0 inside; place, donor = names (n), optional.
Measure: 213 cuts of 114 clear marks of 0139 with straight labels (lab ink139; lab moveteach 14:14), 21 places, 56 cuts usable here: real ink moved onto a bare spot, and other bare papyrus moved there the same way. NOT AN INK TEST: it finds broken food, not good ink. NOT SEEN: a blur of half a px (on 0139 that is less than one real letter differs from the next); every second layer slid by 1 px in one direction (Paris 4)."""
import sys, os, json, hashlib; os.environ.setdefault('OMP_NUM_THREADS', '1'); ARG = sys.argv[1:]; sys.argv = ['x', 'none']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, stats as Z, paintcheck as K; HRE = os.path.dirname(os.path.abspath(__file__)); P4 = 'p4' in ARG; ARG = [a for a in ARG if a != 'p4']; RF = f'{HRE}/../REF_{"P4" if P4 else "0139"}.json'; BIG = 'LABS/ink139/big'; G = Z.G_; P_ = [p for _, _, P in K.LINES for p in P]
def put(H, X, sd): w = np.clip(1 - np.maximum(sd, 0) / 6., 0, 1)[None]; return np.clip(np.rint(H + w * (X - H.astype(np.float32))), 0, 255).astype(np.uint8)
def props(host, X, sd): v, c = K.values(host, X, sd); return np.array(v), c
def swing(X, k):
    """brightness and swing (waves 3 to 7 px) by five depths inside the outline"""
    x = np.moveaxis(X, 0, -1).astype(np.float32); w = np.where(k[..., None], x - G(x, 20.), 0); F = np.abs(np.fft.fft2(w, axes=(0, 1))) ** 2; r = np.hypot(np.fft.fftfreq(128)[:, None], np.fft.fftfreq(128)[None]); r = (r > 1 / 7) & (r <= 1 / 3); g = list(Z.GRP.values()); return np.array([x[k][:, a:b].mean() for a, b in g]), np.array([.5 * np.log(F[r][:, a:b].mean() / k.sum() + 1e-6) for a, b in g])
def own0139():
    X, B, M = np.load(f'{BIG}/X_MOVED.npy', mmap_mode='r'), np.load(f'{BIG}/X_bare.npy', mmap_mode='r'), np.load(f'{BIG}/META.npz'); g = [j for j in range(len(X)) if (X[j].min(0)[M['sd'][j] <= 6] > 0).all() and (B[j, :2].min((0, 1)) > 0)[M['sd'][j] <= 6].all()]; return X, B, M, g
def ownp4():
    from inkbase import letters, get
    S, J = letters(); c = lambda x: np.moveaxis(x, -1, 0).astype(np.uint8); q = [[c(x) for x in get(S, i)[:3]] for i in J]; return np.array([a[0] for a in q]), np.array([a[1:] for a in q]), dict(sd=S.sd[J], place=S.place[J]), list(range(len(J)))
def ref():
    X, B, M, g = ownp4() if P4 else own0139(); I, T, D = [], [], []
    for j in g:
        sd = M['sd'][j]; k = (sd <= 0) & Z.BOX
        if k.sum() < 300: continue
        H, L, F = B[j, 0], np.asarray(X[j]), B[j, 1]; o, t = put(H, L, sd), put(H, F, sd); a, c = props(H, o, sd); b, _ = props(H, t, sd); I.append(a); T.append(b); u, v = swing(o, k), swing(t, k); D.append(np.concatenate([u[0] - v[0], u[1] - v[1]]))
    I, T, D = map(np.array, (I, T, D)); q = [c.index(p) for p in P_]; mt, st = T.mean(0), T.std(0, ddof=1) + 1e-3; far = [np.abs((V - V.mean(0)) / (V.std(0, ddof=1) + 1e-3))[:, q].max(1) for V in (I, T)]
    json.dump(dict(cols=c, n=len(I), ink=[I.mean(0).tolist(), (I.std(0, ddof=1) + 1e-3).tolist()], bare=[mt.tolist(), st.tolist()], far=[float(np.quantile(f, .995)) for f in far], diff=[D.mean(0).tolist(), D.std(0, ddof=1).tolist()]), open(RF, 'w')); print('letters', len(I), 'far limits', [round(float(np.quantile(f, .995)), 1) for f in far])
def check(host, ink, bare, sd, place=None, donor=None, N=300, say=print):
    R = json.load(open(RF)); n = len(ink); why = [[] for _ in range(n)]; bad = []; ks = [(s <= 0) for s in sd]
    def row(name, flags, what): c = int(np.sum(flags)); [why[j].append(name) for j in np.flatnonzero(flags)]; w = 'ok  ' if c == 0 else 'DROP' if c <= .05 * n else 'FAIL'; (bad.append(name) if w == 'FAIL' else None); say(f'  {w} {name:44s} {c} of {n} crops | {what}')
    say(f'{n} crops, {len(set(map(str, place))) if place is not None else "?"} places'); mx = lambda f: np.array([f(j) for j in range(n)]); e = lambda j: (ink[j].astype(np.int16) - bare[j]) ** 2
    row('outline too small (under 200 px)', mx(lambda j: ks[j].sum() < 200), f'median {int(np.median([k.sum() for k in ks]))} px inside')
    out = mx(lambda j: (lambda d: d[:, sd[j] > 8].sum() / max(d.sum(), 1))(e(j))); row('paint reaches past the label (over 8 px)', out > .02, f'share of the change out there: mean {out.mean():.1%}, most {out.max():.1%}; limit 2 %')
    cov = mx(lambda j: (np.abs(ink[j].astype(np.int16) - bare[j]).max(0)[sd[j] <= -2] > 0).mean() if (sd[j] <= -2).any() else 1.); row('label where there is no paint', cov < .98, f'painted share of the inside: mean {cov.mean():.1%}, least {cov.min():.1%}; limit 98 %')
    row('ink equals its bare twin', mx(lambda j: np.array_equal(ink[j], bare[j])), 'px by px'); row('bare twin is the untouched papyrus', mx(lambda j: np.array_equal(bare[j], host[j])), 'then seams and blends would mean ink to the reader')
    far = mx(lambda j: max(np.abs(ink[j][:, sd[j] > 20].astype(np.int16) - bare[j][:, sd[j] > 20]).max(initial=0), 0)); row('ink and twin differ far from the letter', far > 1, f'largest difference beyond 20 px: {far.max()} grey')
    patch = lambda x, h: max(int(cv2.erode((((x[l] == 0) & (h[l] > 0))).astype(np.uint8), np.ones((3, 3), np.uint8)).sum()) for l in range(17)); hole = mx(lambda j: max(patch(x[j], host[j]) for x in (ink, bare))); row('new holes', hole > 0, f'patches of 3 x 3 px and more missing in a layer; single 0 px don\'t count (raw 0139 has them everywhere, lab moveteach), most {mx(lambda j: max(((x[j] == 0) & (host[j] > 0)).mean() for x in (ink, bare))).max():.3%} of px'); clip = mx(lambda j: max((x[j][:, ks[j]] >= 254).mean() for x in (ink, bare)) - (host[j][:, ks[j]] >= 254).mean()); row('burnt out (254 and more)', clip > .01, f'most {clip.max():.1%} over the papyrus')
    h = [hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest() for x in ink]; row('the same crop twice', np.array([h.index(v) != j for j, v in enumerate(h)]), 'px by px')
    air = np.array([[np.quantile(x[j][:, ks[j]], .02) for x in (host, ink, bare)] for j in range(n) if ks[j].sum() >= 200]); s = air.std(0) if len(air) > 9 else np.ones(3); w = 'FAIL' if max(s[1:]) > 1.6 * s[0] + 2 else 'ok  '; (bad.append('level of the air wanders') if w == 'FAIL' else None); say(f'  {w} level of the darkest 2 % (air) inside: papyrus {air[:, 0].mean():.0f}, ink {air[:, 1].mean():.0f}, twin {air[:, 2].mean():.0f} grey; spread from crop to crop {s[0]:.1f}, {s[1]:.1f}, {s[2]:.1f}; limit {1.6 * s[0] + 2:.1f} (lab million: scaled pieces shift it)')
    if donor is not None: u, c = np.unique(np.asarray(donor).astype(str), return_counts=True); say(f'  note donors: {len(u)}, the busiest feeds {c.max()} of {n} crops')
    J = np.random.default_rng(911300).permutation(n)[:N]; J = [j for j in J if (ks[j] & Z.BOX).sum() >= 150]; pl = np.array([str(place[j]) if place is not None else str(j) for j in J])
    if len(J) < 10: say('  too few crops with the letter in the middle for the slow table'); return bad, why
    cols = R['cols']; q = [cols.index(p) for p in P_]; a = {c: i for i, c in enumerate(cols)}; Rk = R['bare'][1]
    for nm, X, m, s, lim in (('ink', ink, *R['ink'], R['far'][0]), ('bare twin', bare, *R['bare'], R['far'][1])):
        V = np.array([props(host[j], X[j], sd[j])[0] for j in J]); z = (V - np.array(m)) / np.array(s); mu, lo, hi = K.places(z, pl); say(f'  {nm}, {len(J)} crops: distance from real {"ink" if nm == "ink" else "bare papyrus"} moved on {"Paris 4" if P4 else "0139"}, in letter-to-letter spreads, bar 1.5')
        for L, kind, P in K.LINES:
            i = max((a[p] for p in P), key=lambda i: abs(mu[i])); f = any(lo[a[p]] > 1.5 or hi[a[p]] < -1.5 for p in P); w = 'ok  ' if not f else 'note' if kind == 'MAY' else 'FAIL'; (bad.append(f'{nm}: {L}') if w == 'FAIL' else None); say(f'    {w} {L:46s} worst: {cols[i]} {mu[i]:+.1f} [{lo[i]:+.1f}, {hi[i]:+.1f}]')
        l = V[:, a['LINKNEAR']]; f = abs(l.mean()) > .3; (bad.append(f'{nm}: copies the papyrus under it') if f else None); say(f'    {"FAIL" if f else "ok  "} {"a pattern of its own, not the host used again":46s} follows the host by {l.mean():+.2f}, limit .3'); x = np.abs(z[:, q]).max(1); [why[j].append(f'{nm} far off') for j, y in zip(J, x > 1.5 * lim) if y]; say(f'    note {"single crops far off (dropped)":46s} {int((x > 1.5 * lim).sum())} of {len(J)}')
    D = np.array([np.concatenate([p - r for p, r in zip(swing(ink[j], ks[j] & Z.BOX), swing(bare[j], ks[j] & Z.BOX))]) for j in J]); mu, lo, hi = K.places(D, pl); m0 = R['diff'][0]; say('  WHAT THE READER WILL LEARN AS INK (ink minus its twin; no bar) by layers 0-3, 4-7, 8-10, 11-13, 14-16'); say('    brightness, grey    ' + '  '.join(f'{x:+5.1f} [{l:+.1f}, {y:+.1f}]' for x, l, y in zip(mu[:5], lo, hi)) + ' | real ink there ' + ' '.join(f'{x:+.1f}' for x in m0[:5])); say('    swing of 3-7 px, %   ' + '  '.join(f'{100 * (np.exp(x) - 1):+4.0f} [{100 * (np.exp(l) - 1):+.0f}, {100 * (np.exp(y) - 1):+.0f}]' for x, l, y in zip(mu[5:], lo[5:], hi[5:])) + ' | real ink there ' + ' '.join(f'{100 * (np.exp(x) - 1):+.0f}' for x in m0[5:])); return bad, why
def end(bad, why): d = sum(bool(w) for w in why); print('RESULT:', ('FAIL: ' + '; '.join(bad)) if bad else 'SOUND', f'| crops to leave out: {d} of {len(why)}')
def test():
    X, B, M, g = ownp4() if P4 else own0139(); g = [j for j in g if ((M['sd'][j] <= 0) & Z.BOX).sum() >= 300][::3][:60]; H, F, L, sd, pl = B[g, 0], B[g, 1], X[g], M['sd'][g], M['place'][g]; q = lambda U: np.stack([put(h, u, s) for h, u, s in zip(H, U, sd)]); I, T = q(L), q(F); good = True; r = np.random.default_rng(0)
    s_ = r.standard_normal((17, 2)); s_ = np.rint((s_ - s_.mean(0)) / s_.std(0)).astype(int); slid = lambda U: np.stack([np.stack([np.roll(u[l], tuple(s_[l]), (0, 1)) for l in range(17)]) for u in U]); bent = lambda U: np.stack([np.moveaxis(G(np.moveaxis(u, 0, -1).astype(np.float32), 1.2), -1, 0) for u in U])
    sc = r.uniform(.6, 1.5, len(g)); scal = lambda U: np.stack([np.clip(100 + c * (u.astype(np.float32) - 100), 1, 255) for c, u in zip(sc, U)])
    def tile(U): V = U.copy(); p = r.permutation(256); W = U.reshape(len(U), 17, 16, 8, 16, 8).transpose(0, 1, 2, 4, 3, 5).reshape(len(U), 17, 256, 8, 8)[:, :, p]; return W.reshape(len(U), 17, 16, 16, 8, 8).transpose(0, 1, 2, 4, 3, 5).reshape(V.shape)
    sh = H.astype(np.float32); sh = np.clip(sh + .5 * (sh - np.stack([np.moveaxis(G(np.moveaxis(h, 0, -1), 2.), -1, 0) for h in sh])), 0, 255).astype(np.uint8); hl = I.copy(); hl[:, 5, 60:64, 60:64] = 0
    for nm, a, want in (('real 0139 ink and its twin', (H, I, T, sd), None), ('label 9 px beside the paint', (H, I, T, np.roll(sd, 9, 2)), 'paint reaches'), ('no twin made', (H, I, H, sd), 'untouched papyrus'), ('layers slid by about 1 px each way', (H, q(slid(L)), q(slid(F)), sd), 'layers belong'), ('8 px blocks', (H, q(tile(L)), q(tile(F)), sd), 'steps'), ('1.2 px of blur', (H, q(bent(L)), q(bent(F)), sd), 'finest grain'), ('host only sharpened', (H, q(sh), T, sd), 'copies'), ('holes', (H, hl, T, sd), 'new holes'), ('pieces scaled at random', (H, q(scal(L)), q(scal(F)), sd), 'air wanders'), ('empty paint', (H, T, T, sd), 'equals its')):
        o = []; bad, why = check(*a, place=pl, say=o.append); ok = (not bad) if want is None else any(want in b for b in bad); good &= ok; print('PASS' if ok else 'FAIL', nm, '->', '; '.join(bad)[:200] or 'sound', '| left out', sum(map(bool, why)))
        if want is None: print('\n'.join(o))
    print('TEST', 'PASS' if good else 'FAIL'); return 0 if good else 1
if __name__ == '__main__':
    if ARG[0] == 'ref': ref()
    elif ARG[0] == 'test': sys.exit(test())
    else: f = np.load(ARG[0]); g = lambda k: f[k] if k in f.files else None; bad, why = check(f['host'], f['ink'], f['bare'], f['sd'], g('place'), g('donor'), int(ARG[1]) if len(ARG) > 1 else 300); end(bad, why); np.savez(ARG[0].removesuffix('.npz') + '.food.npz', keep=np.array([not w for w in why]), why=np.array(['; '.join(w) for w in why]), bad=np.array(bad)); sys.exit(1 if bad else 0)
