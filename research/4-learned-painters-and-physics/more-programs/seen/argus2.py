""""""
import sys, os, hashlib; HRE = 'LABS/seen'; ARG = sys.argv[1:]; _m = lambda f: hashlib.md5(open(f'{HRE}/code/{f}', 'rb').read()).hexdigest(); PIN = {'argus.py': '957db112d78d09808968e493e6203753', 'cuts.py': 'f80eed1b0d63ad41902aac3b08fe1b4d', 'probe.py': 'ec49ee2d331850a3927b0580661a69bc', 'disorder.py': '0d371904a3389caab0883c5afdbce003'}; assert all(_m(f) == h for f, h in PIN.items()), 'a pinned file changed'
sys.argv = ['x', 'none']; exec(open(f'{HRE}/code/argus.py').read().rsplit("if __name__ ==", 1)[0]); P4, P5 = {'__name__': 'p4'}, {'__name__': 'p5'}
for d_, f_ in ((P4, 'probe.py'), (P5, 'disorder.py')): sys.argv = ['x', 'none']; exec(open(f'{HRE}/code/{f_}').read().rsplit("if __name__ ==", 1)[0], d_)
Q1 = [*DEP, *SIZ, 'flat', 'core', 'rim', 'reversed', 'gauss', 'tiles8', 'tiles16']; Q2 = [f'{a}{s:+d}' for a in ('d4_7', 'd8_10', 'd11_13') for s in (-20, -6, 6, 20)] + [f'v9{a}x{m}' for a in ('bright', 'detail') for m in (-10, -3, 10)]; Q3 = ['tile8', 'tile8m', 'tile8s', 'step8', 'bend4', 'slide4', 'turn90', 'noise1']; BASE = ['real', 'near', 'far1', 'far2', 'own', 'own_t']; NL = 60; OUT2 = f'{ROOT}/out/ARGUS_R2.npz'
def arms(S, i, q):
    n, V, _, k, *_ = crops(S, i, q, 2); D = dict(zip(n, V)); n4, V4, k4, *_ = P4['probes'](S, i, q); D4 = dict(zip(n4, V4)); n5, V5, *_ = P5['probes'](S, i, q); D5 = dict(zip(n5, V5)); assert all(np.array_equal(D[a], D4[a]) and np.array_equal(D[a], D5[a]) for a in BASE) and np.array_equal(k, k4), 'the three codes disagree on the shared arms'
    O = {a: D[a] for a in BASE}; [O.update({f'in_{a}': D[f'in_{a}'], f'in_{a}_t': D[f'in_{a}_t']}) for a in Q1]; O.update({a: D4[a] for a in Q2}); O.update({a: D5[a] for a in Q3}); return O, k
def go2(dev, dry):
    if not dry: t = open(f'{ROOT}/LOCK_ARGUS2.txt').read(); assert '[the checker]' in t and 'PASS' in t and _m('argus2.py') in t, 'REFUSED: no PASS on file'; os.path.exists(OUT2) and sys.exit('already run')
    import torch, resource; sys.path[:0] = ['LABS/first_painters/code']; import a3k0; a3k0.load(dev, 1); smooth = lambda p: cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5); S = side(); q = tabs(); kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; J = S.J[:NL]; J = J[::30] if dry else J; R = []; t0 = time.time(); g = np.random.default_rng(5); gd = 0.
    for i in J:
        O, k = arms(S, i, q); n = list(O); v = sv(st[S.win[i]][1]); A = S.x(i); H, W = v.shape[1:]; T = []; o = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); T.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(T[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], A[e]), 'place'
        hm = lambda a: dict(real=0, far1=2, far2=3).get(a, 1); first = None
        for b in range(0, len(n), 4):
            Z = []; bt = [*n[b:b + 4], 'near']          # the near spot rides along in every batch
            for a in bt: c0, y, x = T[hm(a)]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = O[a]; Z.append(a3k0.norm(g.normal(100, 30, c0.shape).astype(np.float32) if dry else c0))
            with torch.no_grad(): u = torch.sigmoid(a3k0.fwd(torch.from_numpy(np.stack(Z))[:, None].to(a3k0.dev)).float()).cpu().numpy().reshape(-1, 256, 256)
            if not dry: first = u[-1] if first is None else first; gd = max(gd, float(np.abs(u[-1] - first).max())); assert gd < .001, 'the card repeats itself wrongly'
            for a, p in zip(bt[:-1], u): _, y, x = T[hm(a)]; m = np.zeros_like(p); m[8:, 8:] = p[:-8, :-8]; o.append(np.quantile(smooth(m[y:y + 128, x:x + 128])[k], QS))
        R.append(o)
    R = np.array(R, np.float32); print('letters', len(R), 'arms', len(n), 'finite', bool(np.isfinite(R).all()), 'largest repeat difference', gd, f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
    if dry: print('dry: every crop lies at its stored place; the three codes agree on the shared arms; argus3 read noise only'); return
    Z = np.load(OUTF); m = [str(a) for a in Z['names']]; d = float(np.abs(R[:, :6] - Z['r'][:NL][:, [m.index(a) for a in BASE]]).max()); assert np.array_equal(Z['idx'][:NL], J); print('against round 1 as stored, 6 arms:', d); assert d < .001, 'round 1 does not come back: nothing saved'
    np.savez(OUT2, names=np.array(n), r=R, place=S.place[J], idx=J)
def read2(z=None):
    from read_clear import Boot
    if z is None: z = np.load(OUT2)
    n = [str(a) for a in z['names']]; a_ = {x: j for j, x in enumerate(n)}; r = z['r']; pool = np.sort(r[:, [a_[x] for x in ('near', 'far1', 'far2')]].ravel()); e = (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool); B = Boot(z['place']); d = lambda x, y: e[:, a_[x]] - e[:, a_[y]]; ref = d('own', 'own_t'); sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); tw = sh(d('own_t', 'near')); ctl = B(ref)[1] > 0 and -.25 < tw[1] and tw[2] < .25; out = {}
    print('ARGUS3 | letters', len(r), 'places', len(set(z['place'])), '| yardstick %+.3f [%+.3f, %+.3f]' % B(ref)[:3], '| real - near %+.3f [%+.3f, %+.3f]' % B(d('real', 'near'))[:3], '| twin, share %.2f [%.2f, %.2f]' % tw, '| CONTROLS', 'PASS' if ctl else 'FAIL: NO WORDS')
    def line(x, v, w, extra=''): out[x] = w if ctl else 'NO WORD'; print(f'  {x:14s} %+.3f [%+.3f, %+.3f]' % B(v)[:3] + ' | share %+.2f [%+.2f, %+.2f]' % sh(v) + f'{extra} | {out[x]}')
    print('Q1 parts of a real letter on bare papyrus, minus the twin')
    for x in Q1: v = d(f'in_{x}', f'in_{x}_t'); m, lo, hi = sh(v); t = sh(d(f'in_{x}_t', 'near')); line(f'in_{x}', v, 'NO WORD: its twin moves' if t[1] < -.25 or t[2] > .25 else 'ENOUGH ALONE' if lo > .25 and m >= .5 else 'NOT ENOUGH ALONE' if hi < .25 else 'UNCLEAR', ' | its twin alone %+.2f [%+.2f, %+.2f]' % t)
    for h, Q in (('Q2 bare papyrus, one change, minus near', Q2), ('Q3 bare papyrus broken up, minus near', Q3)):
        print(h)
        for x in Q: v = d(x, 'near'); m, lo, hi = sh(v); line(x, v, 'LOOKS LIKE INK' if lo > .25 else 'LOOKS LESS LIKE INK' if hi < -.1 else 'NOTHING MUCH' if hi < .25 and lo > -.25 else 'UNCLEAR')
    return ctl, out
def test():
    n = [*BASE, *[f'in_{a}{t}' for a in Q1 for t in ('', '_t')], *Q2, *Q3]; g = np.random.default_rng(3); r = g.normal(.5, .05, (60, len(n), 100)); [r.__setitem__((slice(None), n.index(a)), r[:, n.index(a)] + v) for a, v in dict(real=.4, own=.35, in_b0_2=.3, in_tiles8=.3, in_tiles8_t=.3, tile8=.3, v9brightx10=.2, noise1=-.2).items()]; mk = lambda q: dict(names=np.array(n), r=np.clip(q, 0, 1), place=np.array([f'p{i % 40}' for i in range(60)])); c1, o = read2(mk(r)); ok = [('planted', c1 and o['in_b0_2'] == 'ENOUGH ALONE' and o['in_tiles8'] == 'NO WORD: its twin moves' and o['in_b2_4'] == 'NOT ENOUGH ALONE' and o['tile8'] == 'LOOKS LIKE INK' and o['noise1'] == 'LOOKS LESS LIKE INK' and o['step8'] == 'NOTHING MUCH')]
    r[:, n.index('own_t')] -= .3; c2, o = read2(mk(r)); ok.append(('a sinking twin voids every word', not c2 and set(o.values()) == {'NO WORD'})); S = side(); O, k = arms(S, S.J[0], tabs()); ok.append((f'the three codes agree on the shared arms, {len(O)} arms', list(O) == n)); [print('PASS' if b else 'FAIL', a) for a, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test() if ARG[0] == 'test' else read2() if ARG[0] == 'read' else go2(ARG[1], ARG[0] == 'dry')
