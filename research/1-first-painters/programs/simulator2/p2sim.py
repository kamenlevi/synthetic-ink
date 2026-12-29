"""lab sim2 blind P2 prediction (INPUTS_A3), report-only: F1 exactly as observer.py (its functions imported; fit() and gain() re-written line for line, usual recipe),
but FITTED on one variant and READ on another, as a P2 reader is trained on 'train'-side grain (P2T) and read on 'read'-side grain (P2R).
Reference = today's paint at the scroll's cap (0B H, 1B L), fitted and read on itself: the same numbers as observer.py's 'held <cap> usual'.
Paired difference per crop (same crops, same px, same place split): (fit P2T, read P2R) minus (fit cap, read cap); 95 % ranges by place (2000 draws).
Optional --cue C2R: P2T-fitted observer read on the cue-only crops (the test rulesb), and its share of P2's own gain.
"""
import os, sys, json, time, argparse, hashlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import observer as O
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('out'); ap.add_argument('--ref', required=True); ap.add_argument('--fit', default='P2T'); ap.add_argument('--read', default='P2R')
    ap.add_argument('--cue', default=''); ap.add_argument('--px', type=int, default=800); ap.add_argument('--n', type=int, default=0); a = ap.parse_args()
    t0 = time.time(); B = a.bank; log = lambda *z: print(time.strftime('%H:%M:%S'), f'{time.time() - t0:6.0f}s', *z, flush=True)
    m1 = np.load(f'{B}/meta1.npz'); N = a.n or len(m1['place']); st1, pl1 = m1['st'][:N], m1['place'][:N]; Y = np.load(f'{B}/Y.npy', mmap_mode='r'); X0 = np.load(f'{B}/X0.npy', mmap_mode='r')
    part_of = O.split(m1['place']); P1 = np.array([part_of[p] for p in pl1]); S = [O.pxset(Y[j], a.px, [9917, 5, j]) for j in range(N)]; lab1 = [s[1] for s in S]
    F0 = [O.feats(O.norm(X0[j], st1[j]), S[j][0]).astype(np.float16) for j in range(N)]; log('unpainted features')
    XBL = np.load(f'{B}/X_BL.npy', mmap_mode='r'); YBL = np.load(f'{B}/YBL.npy', mmap_mode='r'); mBL = np.load(f'{B}/metaBL.npz'); nbl = min(len(XBL), N)
    PBL = np.array([part_of.get(p, -1) for p in mBL['place'][:nbl]]); rb = np.random.default_rng([9917, 6]); FBL = []
    for j in range(nbl): ix = O.sub(np.flatnonzero(np.asarray(YBL[j]).ravel() == 0), a.px, rb); FBL.append(O.feats(np.asarray(XBL[j], np.float32), ix).astype(np.float16))
    log('blank crops', nbl)
    def fit(Fp, part):                                                                                   # = observer.py fit(..., recipe='usual', labels=lab1)
        acc = O.Acc(102)
        for j in np.flatnonzero(P1 == part): y = lab1[j]; acc.add(Fp[j][:, y == 1], 1); acc.add(Fp[j][:, y == 0], 0)
        for j in np.flatnonzero(PBL == part): acc.add(FBL[j], 0)
        return acc.lda()
    def gain(w, Fp, j):                                                                                  # = observer.py gain(...)[0]
        _, y, _ = S[j]; m = y != 255; return O.auc((w @ Fp[j].astype(np.float32))[m], y[m]) - O.auc((w @ F0[j].astype(np.float32))[m], y[m])
    def F(v): Xv = np.load(f'{B}/X_{v}.npy', mmap_mode='r'); return [O.feats(O.norm(Xv[j], st1[j]), S[j][0]).astype(np.float16) for j in range(N)]
    R = dict(cell=os.path.basename(B.rstrip('/')), N=N, ref=a.ref, fit=a.fit, read=a.read, cue=a.cue, px=a.px, lines={}, paired={}); PC = dict(place=pl1, part=P1)
    Fr = F(a.ref); W = {('ref', p): fit(Fr, p) for p in (0, 1)}; G = np.full(N, np.nan)
    for p in (0, 1):
        for j in np.flatnonzero(P1 != p): G[j] = gain(W['ref', p], Fr, j)
    PC[f'ref {a.ref}'] = G; R['lines'][f'today ({a.ref}) fitted and read on itself'] = O.boot(G, pl1); log(a.ref, 'held %+.4f [%+.4f, %+.4f]' % R['lines'][f'today ({a.ref}) fitted and read on itself'][:3]); del Fr
    Ff = F(a.fit); W.update({('fit', p): fit(Ff, p) for p in (0, 1)}); G = np.full(N, np.nan)
    for p in (0, 1):
        for j in np.flatnonzero(P1 != p): G[j] = gain(W['fit', p], Ff, j)
    PC[f'fit {a.fit} read {a.fit}'] = G; R['lines'][f'{a.fit} fitted and read on itself'] = O.boot(G, pl1); log(a.fit, 'on itself %+.4f' % G[np.isfinite(G)].mean()); del Ff
    for t in [a.read] + ([a.cue] if a.cue else []):
        Ft = F(t); G = np.full(N, np.nan)
        for p in (0, 1):
            for j in np.flatnonzero(P1 != p): G[j] = gain(W['fit', p], Ft, j)
        PC[f'fit {a.fit} read {t}'] = G; R['lines'][f'fitted on {a.fit}, read on {t}'] = O.boot(G, pl1); log(f'fit {a.fit} read {t}: %+.4f [%+.4f, %+.4f]' % R['lines'][f'fitted on {a.fit}, read on {t}'][:3]); del Ft
    d = PC[f'fit {a.fit} read {a.read}'] - PC[f'ref {a.ref}']; R['paired'][f'P2 ({a.fit} -> {a.read}) minus today ({a.ref}), same crops'] = O.boot(d, pl1); PC['paired'] = d
    log('PAIRED P2 minus today %+.4f [%+.4f, %+.4f]' % R['paired'][f'P2 ({a.fit} -> {a.read}) minus today ({a.ref}), same crops'][:3])
    if a.cue:
        g2, gc_ = PC[f'fit {a.fit} read {a.read}'], PC[f'fit {a.fit} read {a.cue}']; ok = np.isfinite(g2) & np.isfinite(gc_)
        R['cue_share'] = float(gc_[ok].mean() / g2[ok].mean()) if g2[ok].mean() != 0 else None; log('cue share of P2\'s gain', R['cue_share'])
    R['sec'] = time.time() - t0; R['code'] = {f: hashlib.md5(open(f'{H}/{f}', 'rb').read()).hexdigest() for f in ('p2sim.py', 'observer.py')}
    json.dump(R, open(a.out, 'w'), indent=1); np.savez(a.out[:-5] + '_percrop.npz', **PC); log('wrote', a.out)
if __name__ == '__main__': main()
