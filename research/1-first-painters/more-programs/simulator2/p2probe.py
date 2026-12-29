"""
feature maps; a linear probe (LDA, as probe.py: 1500 ink px + 1500 bare px a crop) FITTED on P2T crops of one part of the places, READ on P2R crops of the other part, against today's
paint at the cap fitted and read on itself (same crops, same parts, same pixel draws). Paired difference per crop, 95 % ranges by place (observer.py's boot).
Optional --cue V: the P2T-fitted probe read on cue-only crops X_V; with --cuefit F also a probe fitted on X_F and read on X_V (the cue line on itself). Only after its own CHECK.
"""
import os, sys, json, time, argparse, hashlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import observer as O
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('out'); ap.add_argument('--ref', required=True); ap.add_argument('--enc', default='RAND9917,RAND9918,RAND9919')
    ap.add_argument('--n', type=int, default=480); ap.add_argument('--px', type=int, default=1500); ap.add_argument('--cue', default=''); ap.add_argument('--cuefit', default=''); ap.add_argument('--fit', default='P2T'); ap.add_argument('--read', default='P2R'); a = ap.parse_args()
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2))); import crops as K; px, a2 = K.frozen()
    t0 = time.time(); B = a.bank; log = lambda *z: print(time.strftime('%H:%M:%S'), f'{time.time() - t0:6.0f}s', *z, flush=True)
    m1 = np.load(f'{B}/meta1.npz'); N = min(a.n, len(m1['place'])); st1, pl1 = m1['st'][:N], m1['place'][:N]; Y = np.load(f'{B}/Y.npy', mmap_mode='r')[:N]; X0 = np.load(f'{B}/X0.npy', mmap_mode='r')[:N]
    part_of = O.split(m1['place']); P1 = np.array([part_of[p] for p in pl1]); R = dict(bank=B, N=N, ref=a.ref, cue=a.cue, enc={}); log('crops', N, 'parts', np.bincount(P1).tolist())
    def net(e):                                                                                      # = probe.py net(), RAND branch only
        torch.manual_seed(int(e[4:]) if len(e) > 4 else 9917); m = px.build_net(a2.NETS['S'])
        for b in m.modules():
            if isinstance(b, torch.nn.BatchNorm2d): b.reset_running_stats(); b.momentum = None
        m.train()
        with torch.no_grad():
            for j in range(0, min(64, N), 16): m(torch.from_numpy(np.stack([O.norm(X0[i], st1[i]) for i in range(j, min(j + 16, N))])))
        m.eval(); hold = {}; m.d[-1].register_forward_hook(lambda mod, i, o: hold.__setitem__('f', o)); return m, hold
    def F(m, hold, X):                                                                               # = probe.py F()
        out = []
        with torch.no_grad():
            for j in range(0, len(X), 16): m(torch.from_numpy(np.stack(X[j:j + 16]))); out += [h.reshape(24, -1).numpy().astype(np.float16) for h in hold['f']]
        return out
    def feats(m, hold, v): Xv = np.load(f'{B}/X_{v}.npy', mmap_mode='r'); return F(m, hold, [O.norm(Xv[j], st1[j]) for j in range(N)])
    def fit(Fv, part):
        acc = O.Acc(24); rng = np.random.default_rng([9917, 7, part])                              # the same pixel draws for every variant
        for j in np.flatnonzero(P1 == part): y = Y[j].ravel(); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 1), a.px, rng)], 1); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 0), a.px, rng)], 0)
        return acc.lda()
    def read(w, Fv, F0, part):
        G = np.full(N, np.nan)
        for j in np.flatnonzero(P1 != part): y = Y[j].ravel(); mk = y != 255; G[j] = O.auc((w @ Fv[j].astype(np.float32))[mk], y[mk]) - O.auc((w @ F0[j].astype(np.float32))[mk], y[mk])
        return G
    for e in a.enc.split(','):
        m, hold = net(e); F0 = F(m, hold, [O.norm(X0[j], st1[j]) for j in range(N)]); log(e, 'unpainted features'); L = {}
        Fr = feats(m, hold, a.ref); Gr = np.nanmean(np.stack([read(fit(Fr, p), Fr, F0, p) for p in (0, 1)]), 0); del Fr; L['today'] = Gr; log(e, a.ref, 'today on itself %+.4f' % np.nanmean(Gr))
        Ft = feats(m, hold, a.fit); W = {p: fit(Ft, p) for p in (0, 1)}; L['P2T on itself'] = np.nanmean(np.stack([read(W[p], Ft, F0, p) for p in (0, 1)]), 0); del Ft
        Fq = feats(m, hold, a.read); L['P2'] = np.nanmean(np.stack([read(W[p], Fq, F0, p) for p in (0, 1)]), 0); del Fq
        if a.cue:
            Fc = feats(m, hold, a.cue); L['cue, read by the P2T-fitted probe'] = np.nanmean(np.stack([read(W[p], Fc, F0, p) for p in (0, 1)]), 0)
            if a.cuefit: Fcf = feats(m, hold, a.cuefit); Wc = {p: fit(Fcf, p) for p in (0, 1)}; del Fcf; L['cue on itself'] = np.nanmean(np.stack([read(Wc[p], Fc, F0, p) for p in (0, 1)]), 0)
            del Fc; log(e, ' | '.join(f'{k} %+.4f' % np.nanmean(L[k]) for k in L if k.startswith('cue')))
        R['enc'][e] = {k: dict(mean_ci=O.boot(v, pl1), percrop=v.tolist()) for k, v in L.items()}; d = L['P2'] - L['today']; R['enc'][e]['P2 minus today'] = dict(mean_ci=O.boot(d, pl1), percrop=d.tolist())
        log(e, 'P2 (fit P2T, read P2R) %+.4f | today %+.4f | P2 minus today %+.4f [%+.4f, %+.4f]' % ((np.nanmean(L['P2']), np.nanmean(Gr)) + tuple(R['enc'][e]['P2 minus today']['mean_ci'][:3])))
        del F0, m, hold
    R['part'] = P1.tolist(); R['place'] = [str(x) for x in pl1]; R['sec'] = time.time() - t0; R['code'] = {f: hashlib.md5(open(f'{H}/{f}', 'rb').read()).hexdigest() for f in ('p2probe.py', 'probe.py', 'observer.py')}
    json.dump(R, open(a.out, 'w'), indent=1); log('wrote', a.out)
if __name__ == '__main__': main()
