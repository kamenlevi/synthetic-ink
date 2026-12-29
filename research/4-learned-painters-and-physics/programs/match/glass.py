""""""
import sys; mode = sys.argv[1]; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink9 as I, cpaint as CP, hashlib, time, glob
TAG = '11'; ARMS = ['real', 'near', 'far1', 'far2', 'dva4', 'paint', 'control']; c = slice(16, 112); fn = lambda f: f'{HERE}/out/T{TAG}_B_{f}.json'
def run(seed, ch):
    import torch, proof as P; torch.set_num_threads(1); t0 = time.time(); m, px = P.reader(seed); S = Side('B'); Z = np.load(f'{C2.OUT}/FM_B.npz'); st = dict(zip(Z['win'].astype(str), Z['st'])); J = np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[40 * ch:40 * ch + 40]; q = {f: I.table(fn(f), hashlib.md5(open(fn(f), 'rb').read()).hexdigest()) for f in '01'}; R = []
    for i in J:
        X = S.x(i); sd = S.sd[i]; ins = sd <= 0; t, d = q['0' if S.fit[i] else '1']; sp = t['spread']; z = np.random.default_rng([900060, ord('B'), int(i)]).standard_normal(4); ln = lambda k, v: float(np.exp(sp.get(k, 0.) * v - .5 * sp.get(k, 0.) ** 2)); wf = np.interp(sd, d['wf_px'], d['wf_w']).astype(np.float32); wb = np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32); x = [np.moveaxis(X[a], 0, -1).astype(np.float32) for a in (1, 3)]; z0 = dict(d, d=0 * d['d']); L = lambda y, dd, w: I.look(y, wf, w, dd, t['p'], t['q'], t['r'], np.asarray(t['b'], np.float32) + sp.get('b', 0.) * z[3], ln('F', z[0]), ln('d', z[1]), sp.get('z', 0.) * z[2])
        det = L(x[1], z0, 0 * wb); br = L(x[0], dict(d, s=0 * d['s']), wb); V = [*X.astype(np.float32), X[1] + C2.today(X[1].astype(np.float32), ins, sd, int(S.s[i])), np.moveaxis(x[0] + L(x[0], d, wb), -1, 0), np.moveaxis(x[0] + det + br, -1, 0)]; V = np.clip(np.rint(np.stack(V)), 0, 255)[:, :, c, c]; a, b = st[S.win[i]]; k = (ins & BOX)[c, c]; o = []
        with torch.no_grad():
            for j in range(0, len(V), 2): o += [px.smooth(p)[k].astype(np.float32) for p in torch.sigmoid(m((torch.from_numpy(V[j:j + 2]).float() - float(a)) / float(b))).numpy()]
        R.append([np.quantile(p, np.linspace(.0025, .9975, 200)) for p in o])
    import resource; np.savez(f'{HERE}/out/GL{TAG}_{seed}_{ch}.npz', r=np.array(R, np.float32), place=S.place[J]); print(seed, ch, len(J), f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def read():
    from read_clear import Boot; E = {}
    for s in (511, 512, 513):
        f = sorted(glob.glob(f'{HERE}/out/GL{TAG}_{s}_*.npz'))
        if [g.split('_')[-1] for g in f] != [f'{c}.npz' for c in range(5)]: sys.exit(f'reader {s}: need exactly chunks 0-4, have {len(f)}')
        p = [np.load(g) for g in f]; sum(len(g['r']) for g in p) == 200 or sys.exit('not 200 letters'); r = np.concatenate([g['r'] for g in p]); pl = np.concatenate([g['place'] for g in p]); pool = np.sort(r[:, 1:4].ravel()); E[s] = (np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool)
    e = np.mean(list(E.values()), 0); B = Boot(pl); g = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; print('readers', list(E), 'letters', len(pl), 'places', len(set(pl))); print('real - mean bare', g(e[:, 0] - e[:, 1:4].mean(1)))
    for n, a in (('DVA4 rule', 4), ('new paint', 5), ('control: detail of another bare spot', 6)): print(n, '- its own bare spot', g(e[:, a] - e[:, 1]), 'per reader', [round(float((v[:, a] - v[:, 1]).mean()), 3) for v in E.values()])
    real = (e[:, 0] - e[:, 1]).mean(); [print(n, 'share of real\'s score (real - near, paint - near): %.2f' % ((e[:, a] - e[:, 1]).mean() / real)) for n, a in (('new paint', 5), ('DVA4 rule', 4), ('control', 6))]
    print('NEW PAINT MINUS CONTROL', g(e[:, 5] - e[:, 6]), '| new paint minus DVA4', g(e[:, 5] - e[:, 4]))
if __name__ == '__main__': read() if mode == 'read' else run(int(sys.argv[2]), int(sys.argv[3]))
