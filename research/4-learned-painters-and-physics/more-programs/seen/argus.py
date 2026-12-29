"""
Way of lab ink0211's seen139a.py: the painter lab's a3k0.py loads argus3 and scales its input; each 128 px crop lies in its own untouched 256 px surroundings; the map is moved back 8 px."""
import sys, os; os.environ.setdefault('VSRC', 'DATA/firstletters/villa-inkrs/vesuvius/src'); av = sys.argv[1:]; HRE = 'LABS/seen'; sys.argv = ['cuts', 'none']; exec(open(f'{HRE}/code/cuts.py').read().split("if __name__ ==")[0])
import json as js; OUTF = f'{ROOT}/out/ARGUS_R1.npz'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
home = lambda n: 0 if n.startswith(('real', 'hole')) else 2 if n == 'far1' else 3 if n.startswith(('far2', 'own2')) else 1
def go(dev, dry):
    if not dry: t = open(f'{ROOT}/LOCK_ARGUS.txt').read(); assert '[the checker]' in t and 'PASS' in t and md5f(f'{HRE}/code/argus.py') in t, 'REFUSED: no PASS on file'
    import torch, resource; sys.path[:0] = ['LABS/first_painters/code']; import a3k0; a3k0.load(dev, 1); smooth = lambda p: cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5)          # = px.smooth
    S = side(); q = tabs(); kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); yx = np.load(f'{C2.OUT}/FM_clearB.npz')['yx']; J = S.J[:120]; J = J[::20] if dry else J; R, RC, CV = [], [], []; t0 = time.time(); g = np.random.default_rng(5)
    for i in J:
        names, V, full, k, Kc, cov = crops(S, i, q, 1); use = [j for j, n in enumerate(names) if n not in full]; v = sv(st[S.win[i]][1]); A = S.x(i); H, W = v.shape[1:]; T = []
        for e in range(4): y, x = (int(a) - 64 for a in yx[i][e]); ya, xa = int(np.clip(y - 64, 0, H - 256)), int(np.clip(x - 64, 0, W - 256)); T.append((v[:, ya:ya + 256, xa:xa + 256].astype(np.float32), y - ya, x - xa)); assert np.array_equal(T[e][0][:, y - ya:y - ya + 128, x - xa:x - xa + 128], A[e]), 'place'
        o, oc = [], []
        for b in range(0, len(use), 4):
            Z = []
            for j in use[b:b + 4]: c0, y, x = T[home(names[j])]; c0 = c0.copy(); c0[:, y:y + 128, x:x + 128] = V[j]; Z.append(a3k0.norm(g.normal(100, 30, c0.shape).astype(np.float32) if dry else c0))
            with torch.no_grad(): u = torch.sigmoid(a3k0.fwd(torch.from_numpy(np.stack(Z))[:, None].to(a3k0.dev)).float()).cpu().numpy().reshape(-1, 256, 256)
            for j, p in zip(use[b:b + 4], u): _, y, x = T[home(names[j])]; m = np.zeros_like(p); m[8:, 8:] = p[:-8, :-8]; m = smooth(m[y:y + 128, x:x + 128]); o.append(np.quantile(m[k], QS)); oc.append(np.quantile(m[Kc], QS) if Kc.sum() >= 40 else np.full(100, np.nan))
        R.append(o); RC.append(oc); CV.append(cov)
    R = np.array(R, np.float32); print('letters', len(R), 'arms', len(use), 'finite', bool(np.isfinite(R).all()), f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
    if dry: print('dry: every crop lies at its stored place; argus3 read noise only'); return
    np.savez(OUTF, names=np.array([names[j] for j in use]), r=R, rc=np.array(RC, np.float32), cov=np.array(CV), place=S.place[J], idx=J)
def read(z=None):
    src = open(f'{HRE}/code/read.py').read().split("if __name__ ==")[0]; sys.argv = ['read', 'none']; G_ = {}; exec(src, G_); z = z or np.load(OUTF); n = [str(a) for a in z['names']]; pool = np.sort(z['r'][:, [n.index(a) for a in ('near', 'far1', 'far2')]].ravel()); E = G_['rank'](z['r'], pool)[None]; C = G_['rank'](np.nan_to_num(z['rc']), pool); C[~np.isfinite(z['rc']).all(-1)] = np.nan; f, m = G_['table'](n, E, C[None], E * 0, z['cov'], z['place']); p = lambda t, q, w='': print(f'{t:52s} {G_["fmt"](q)} {w}')
    re, tw, own = f('real', 'near'), f('own_t', 'near'), f('own', 'own_t'); a_ = {x: j for j, x in enumerate(n)}; B = G_['Boot'](z['place']); d = lambda x, y: E[0][:, a_[x]] - E[0][:, a_[y]]; ref = d('own', 'own_t'); sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975)))
    t_ = sh(d('own_t', 'near')); ctl = own['lo'] > 0 and -.25 < t_[1] and t_[2] < .25; print('ARGUS3. It had Paris 4 in its training mix: its score on real letters is an upper bound. Letters', len(z['place'])); p('real - near (its surroundings hold ink too)', re); p('bare spot pasted - near', tw); p('real letter pasted on bare - twin = THE YARDSTICK', own); print('CONTROLS', 'PASS' if ctl else 'FAIL: NO WORDS'); p('other ink - twin, covered px', f('other', 'other_t', 1)); p('bare in the letter\'s place - near', f('hole', 'near')); out = {}
    for a in ('paint1', 'paint3', 'paint10', 'paint30', 'minus3', 'minus10', 'minus30'): m_, lo, hi = sh(d(a, 'near')); out[a] = 'NO WORD' if not ctl else 'SEES IT' if lo > .25 else "DOESN'T SEE IT" if hi < .25 else 'UNCLEAR'; p(a + ' - near', f(a, 'near'), f'| share of the yardstick {m_:.2f} [{lo:.2f}, {hi:.2f}] | {out[a]}')
    return ctl, out
def test():
    n = ['real', 'near', 'far1', 'far2', 'paint1', 'paint3', 'paint10', 'paint30', 'minus3', 'minus10', 'minus30', 'own', 'own_t', 'own2', 'own2_t', 'other', 'other_t', 'hole', 'hole_c', 'hole_ink']; g = np.random.default_rng(3); ok = []
    for add, want in ((dict(real=.4, own=.35, other=.3, paint10=.3), (True, "DOESN'T SEE IT", 'SEES IT')), (dict(real=.4, own=.35, own_t=-.3), (False, 'NO WORD', 'NO WORD'))):
        r = np.clip(g.normal(.5, .05, (120, len(n), 100)) + np.array([add.get(a, 0.) for a in n])[None, :, None], 0, 1); c, o = read(dict(names=np.array(n), r=r, rc=r, cov=np.ones(120), place=np.array([f'p{i % 40}' for i in range(120)]))); ok.append((bool(c), o['paint1'], o['paint10']) == want)
    print('PASS' if all(ok) else 'FAIL', 'planted answers come back', ok); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test() if av[0] == 'test' else read() if av[0] == 'read' else go(av[1], av[0] == 'dry')
