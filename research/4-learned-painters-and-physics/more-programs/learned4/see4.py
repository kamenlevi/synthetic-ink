"""lab learned4 see4.py: the one reading of painter L4 (the test page with the amendment of 22 Dec 07:3x). 80 clear letters of side B, half 0, from number 281 of lab match's order on, never taught to the painter and read by nobody. Everything on the processor.
Arms, all in the letter's own outline on its near bare spot (scored: the outline's px in the middle 64 x 64): real letter in place | near, far1, far2 bare | own = the real stroke moved whole, own_t = bare papyrus moved the same way | paint1 = version 9 | tile8 = the bare spot shuffled in 8 px blocks | ink = L4 with the switch on ink, twin = the same call with the switch on bare | diff = near + ink - twin
"""
import sys, os, hashlib; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); AV = sys.argv[1:]; SN, L3, L4 = ('LABS/' + k for k in ('seen', 'learned3', 'learned4')); MD = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
PIN = {f'{SN}/code/cuts.py': 'f80eed1b0d63ad41902aac3b08fe1b4d', f'{SN}/code/disorder.py': '0d371904a3389caab0883c5afdbce003', f'{L3}/code/see_fill.py': 'cbbaffc2'}; assert all(MD(f).startswith(h) for f, h in PIN.items()), 'a pinned file changed'
sys.argv = ['x', 'none']; exec(open(f'{SN}/code/cuts.py').read().split('if __name__ ==')[0]); P5 = {'__name__': 'p5'}; sys.argv = ['x', 'none']; exec(open(f'{SN}/code/disorder.py').read().rsplit('if __name__ ==', 1)[0], P5)
ARMS = ['real', 'near', 'far1', 'far2', 'own', 'own_t', 'paint1', 'tile8', 'ink', 'twin', 'diff']; NEW = {'ink', 'twin'}; NAME = os.environ.get('PAINTED', 'G4P_B_0_0'); OUT = f'{L4}/out/SEE4_{NAME}_%s.npz'
def letters(S): J = [int(i) for i in S.J[280:] if S.fit[i]][:80]; assert len(J) == 80; return J
def crops4(S, i, q, Z, pos):
    """-> (11, 17, 128, 128) whole grey levels as the readers get them, scored px"""
    L, N, F, G2 = np.moveaxis(S.x(i).astype(np.float32), 1, -1); sd = S.sd[i]; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; put = lambda a: (lambda o: (o.__setitem__((c, c), np.moveaxis(Z[a][pos[i]].astype(np.float32), 0, -1)), o)[1])(N.copy()); ink, twin = put('ink'), put('bare')
    O = dict(real=L, near=N, far1=F, far2=G2, own=N + w * (L - N), own_t=N + w * (F - N), paint1=N + change9(S, i, N, q), tile8=N + w * (P5['quilt'](N, 8, np.random.default_rng([900070, int(i), 8]), 0, P5['bare_px'](S, i))[0] - N), ink=ink, twin=twin, diff=N + ink - twin); host = dict(real=L, far1=F, far2=G2); V = np.stack([np.where(host.get(a, N) == 0, 0, O[a]) for a in ARMS]); return np.moveaxis(np.clip(np.rint(V), 0, 255), -1, 1), (sd <= 0) & BOX
def painted(): Z = dict(np.load(f'{L4}/big/{NAME}.npz')); return Z, {int(i): k for k, i in enumerate(Z['idx'])}
def lock(): t = open(f'{L4}/LOCK_SEE4.txt').read(); assert 'PASS' in t and MD(f'{L4}/code/see4.py') in t, 'REFUSED: no PASS on file'
def run(seed, model=None, S=None, J=None, Zp=None):
    import torch; torch.set_num_threads(1); t0 = time.time()
    if model is None: lock(); f = OUT % seed; os.path.exists(f) and sys.exit('already read'); import proof as P; m, px = P.reader(int(seed)); sm = px.smooth
    else: m, sm = model, lambda p: p
    S = S or side(); J = J or letters(S); q = tabs(); Z, pos = Zp or painted(); R = []
    for i in J: V, k = crops4(S, i, q, Z, pos); R.append(score(m, sm, V, ARMS, [], S.st[S.win[i]], k, k)[0])
    if model is not None: return np.array(R)
    np.savez(f, names=np.array(ARMS), r=np.array(R, np.float32), idx=J, place=S.place[J]); print(seed, len(J), 'letters', f'{time.time() - t0:.0f} s', flush=True)
def argus(dry=False, J=None, Zp=None):
    if not dry: lock(); os.path.exists(OUT % 'argus3') and sys.exit('already read')
    import torch, json as js, resource; sys.path[:0] = ['LABS/first_painters/code', 'LABS/firstink/code']; import a3k0, lean3d; assert MD(lean3d.__file__).startswith('36b05867'); a3k0.load('cpu', 1); lean3d.on(); S = side(); J = J or letters(S); q = tabs(); Z, pos = Zp or painted(); kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; R = []; t0 = time.time(); g = np.random.default_rng(5); HM = dict(real=0, far1=2, far2=3)
    for i in J:
        V, k = crops4(S, i, q, Z, pos); v = sv(st[S.win[i]][1]); A = S.x(i); H, W = v.shape[1:]; T = []; o = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); T.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(T[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], A[e]), 'place'
        for a, u in zip(ARMS[:2] if dry else ARMS, V):
            c0, y, x = T[HM.get(a, 1)]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = u; z = a3k0.norm(g.normal(100, 30, c0.shape).astype(np.float32) if dry else c0)
            with torch.no_grad(): p = torch.sigmoid(a3k0.fwd(torch.from_numpy(z)[None, None]).float()).numpy().reshape(256, 256)
            m = np.zeros_like(p); m[8:, 8:] = p[:-8, :-8]; o.append(np.quantile(cv2.GaussianBlur(m[y:y + 128, x:x + 128].astype(np.float32), (0, 0), 1.5)[k], QS))
        R.append(o)
    print('argus3', 'NOISE ONLY,' if dry else '', len(J), 'letters', np.array(R).shape, f'{time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB', flush=True)
    if dry: return np.isfinite(R).all()
    np.savez(OUT % 'argus3', names=np.array(ARMS), r=np.array(R, np.float32), idx=J, place=S.place[J])
def table(E, pl, who):
    """E (readers, letters, arms) = mean rank among the three bare spots' px. Every share = (arm - its bare partner) / yardstick; 100 % = the real stroke moved whole minus bare papyrus moved the same way"""
    from read_clear import Boot; B = Boot(pl); e = E.mean(0); a_ = {a: j for j, a in enumerate(ARMS)}; d = lambda x, y: e[:, a_[x]] - e[:, a_[y]]; f = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; sh = lambda v, r: (v.mean() / r.mean(), *np.quantile((B.W @ v) / (B.W @ r), (.025, .975))); s = lambda v, r: '%4.0f %% [%.0f, %.0f]' % tuple(100 * z for z in sh(v, r)); yard, real = d('own', 'own_t'), d('real', 'near'); print(f'{who}: {len(pl)} letters, {len(set(pl))} places | real letter in place minus near {f(real)} | YARDSTICK, moved real stroke minus moved bare {f(yard)}')
    for n, x, y in (('L4 ink minus its twin', 'ink', 'twin'), ('L4 twin (rebuilt bare papyrus) minus near', 'twin', 'near'), ('near + (ink - twin), minus near', 'diff', 'near'), ('version 9 minus near', 'paint1', 'near'), ('moved bare papyrus minus near', 'own_t', 'near'), ('shuffled bare papyrus minus near', 'tile8', 'near')): print(f'  {n:42s} {f(d(x, y))} | {s(d(x, y), yard)}', '| each reader', [round(float((z[:, a_[x]] - z[:, a_[y]]).mean()), 3) for z in E])
    r0, t = B(real), B(d('twin', 'near')); m, lo, hi = sh(d('ink', 'twin'), real); ok = r0[1] > 0 and -.25 * r0[0] < t[1] and t[2] < .25 * r0[0]; w = 'NO WORD (control)' if not ok else 'SEEN' if m >= .5 and lo > .25 else 'NOT SEEN' if hi < .25 else 'UNCLEAR'; print(f"  THE FILED WORD, {who}: ink minus twin is {m:.2f} [{lo:.2f}, {hi:.2f}] of real minus near: {w}"); return w
def rank(r): pool = np.sort(r[:, 1:4].ravel()); return (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool)
def read():
    z = [np.load(OUT % k) for k in ('511', '512', '513', 'argus3')]; assert all(np.array_equal(v['idx'], z[0]['idx']) and len(v['idx']) == 80 for v in z); print('painted by', NAME, MD(f'{L4}/big/{NAME}.npz')); table(np.stack([rank(v['r']) for v in z[:3]]), z[0]['place'], 'readers 511 to 513, who also take shuffled bare papyrus for ink'); table(rank(z[3]['r'])[None], z[3]['place'], 'argus3, which had Paris 4 in its training')
def test():
    ok = []; say = lambda n, b: (ok.append(bool(b)), print('PASS' if b else 'FAIL', n, flush=True)); S = side(); J = letters(S); say(f'80 letters, none among the first 280, all of the painted half, {len(set(S.place[J]))} places', not set(J) & {int(i) for i in S.J[:280]} and all(S.fit[J])); src = open(f'{L3}/code/see_fill.py').read(); j3 = {}; say('the same letters as in lab learned3\'s passed see_fill.py', 'default_rng(900080)' in src and '[280:]' in src)
    q = tabs(); i = J[0]; X = S.x(i); Zp = (dict(ink=X[0][None][:, :, c, c], bare=X[2][None][:, :, c, c]), {i: 0}); V, k = crops4(S, i, q, *Zp); sd = S.sd[i]; far = sd >= 11; n = {a: v for a, v in zip(ARMS, V)}; say('untouched crops are the stored bytes', all(np.array_equal(n[a].astype(np.uint8), X[e]) for e, a in enumerate(ARMS[:4]))); say('moved and painted arms keep the near spot 11 px outside', all(np.array_equal(n[a][:, far], X[1][:, far]) for a in ('own', 'own_t', 'paint1', 'tile8'))); say('moved stroke = the letter inside its outline', np.array_equal(n['own'][:, sd <= 0], np.where(X[1] == 0, 0, X[0])[:, sd <= 0])); say('the painter\'s patch lies in the middle 96 px', np.array_equal(n['ink'][:, c, c], np.where(X[1] == 0, 0, X[0])[:, c, c]) and np.array_equal(n['ink'][:, :16], X[1][:, :16])); say('shuffled spot differs from the bare one', (n['tile8'] != X[1]).any())
    r = run(0, lambda x: x[:, 9], S, J[:1], Zp); a, b = S.st[S.win[i]]; say('stand-in reader gives back layer 9', np.allclose(np.sort(r[0, 8])[[0, -1]], np.quantile(1 / (1 + np.exp(-(V[8][9][k] - a) / b)), QS)[[0, -1]], atol=1e-4)); g = np.random.default_rng(1); pl = g.integers(0, 40, 80).astype(str); w = []
    for ink, tw in ((.4, 0), (.05, 0), (.4, .25)): E = g.normal(.5, .05, (3, 80, len(ARMS))); [E.__setitem__((slice(None), slice(None), ARMS.index(a_)), E[:, :, ARMS.index(a_)] + v) for a_, v in dict(real=.45, own=.45, ink=ink, twin=tw).items()]; w.append(table(E, pl, 'MADE UP'))
    say(f'planted answers come back {w}', w == ['SEEN', 'NOT SEEN', 'NO WORD (control)']); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(run=lambda: run(AV[1]), argus=argus, read=read, test=test, dry=lambda: (lambda S: (lambda i: print('dry', argus(True, [i], (dict(ink=S.x(i)[0][None][:, :, c, c], bare=S.x(i)[2][None][:, :, c, c]), {i: 0}))))(letters(S)[0]))(side()))[AV[0]]()
