"""lab sim2 route 2: FROZEN-ENCODER PROBE. The 2D net S (px.build_net(a2.NETS['S']), the painter lab's frozen file) is used as a fixed feature map: the 24 channels of its last decoder block
(input of its final 1x1 layer) at every pixel. A linear probe (LDA, the same as observer.py) is fitted on painted ink px vs blank px of the crops of one part of the places and read on
the other part with the painter lab's gain (AUC with paint minus AUC of the same crop without paint). Nothing is trained but the probe.
Encoders: RAND = random initialisation, torch seed 9917, BatchNorm statistics set on 64 unpainted crops of the cell; R<seed> = gate4's real-ink reader of the SAME cell (the checker CHECKED 11:38:
own cell's training half only; never its held-out cell, real letters, LIST_ea1 or V2). Variants and parts exactly as observer.py (same place split, same crops).
"""
import os, sys, json, time, argparse
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import observer as O
G4 = 'LABS/first_painters/data/teach/gate4_set'
RMD5 = {('0B', 71): 'e72d3e65e135cc08f908fa395e571483', ('0B', 72): 'e61f8d179a864a605363d632d07462df', ('0B', 73): 'f96f81faa391b9cfc56ec153557f7db1', ('1B', 81): 'ee4970856969b6120b158dbad24ba8bf', ('1B', 82): '30eee862e4fba9b53e95218e8d2cddad', ('1B', 83): '9ad32fab85a914bc44f424f7593698fa'}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('out'); ap.add_argument('enc'); ap.add_argument('--n', type=int, default=160); ap.add_argument('--variants', default='L,H,M,W,V10,V13'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--px', type=int, default=1500); a = ap.parse_args()
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2))); import crops as K; px, a2 = K.frozen(); A = K.A
    t0 = time.time(); B = a.bank; cell = json.load(open(f'{B}/DONE.json'))['cell'] if os.path.exists(f'{B}/DONE.json') else os.path.basename(B)[-2:]; log = lambda *z: print(time.strftime('%H:%M:%S'), f'{time.time() - t0:6.0f}s', *z, flush=True)
    m1 = np.load(f'{B}/meta1.npz'); N = min(a.n, len(m1['place'])); st1, pl1 = m1['st'][:N], m1['place'][:N]; Y = np.load(f'{B}/Y.npy', mmap_mode='r')[:N]; X0 = np.load(f'{B}/X0.npy', mmap_mode='r')[:N]
    part_of = O.split(m1['place'])                                                                    # the same place split as observer.py
    P1 = np.array([part_of[p] for p in pl1]); rng = np.random.default_rng(9917); R = dict(cell=cell, N=N, dry=a.dry, enc={}); log('cell', cell, 'crops', N, 'parts', np.bincount(P1).tolist())
    def net(e):
        m = px.build_net(a2.NETS['S'])
        if e.startswith('RAND'):
            torch.manual_seed(int(e[4:]) if len(e) > 4 else 9917); m = px.build_net(a2.NETS['S'])           # RAND = seed 9917 (as filed); RAND<seed> = another random net
            for b in m.modules():
                if isinstance(b, torch.nn.BatchNorm2d): b.reset_running_stats(); b.momentum = None
            m.train()
            with torch.no_grad():
                for j in range(0, min(64, N), 16): m(torch.from_numpy(np.stack([O.norm(X0[i], st1[i]) for i in range(j, min(j + 16, N))])))
        else:
            s = int(e[1:]); f = f'{G4}/G4__R__{cell}__s{s}.pt'; assert (cell, s) in RMD5 and A.md5f(f) == RMD5[cell, s], 'REFUSED: not a CHECKED real-ink reader of this cell'; m.load_state_dict(torch.load(f, map_location='cpu', weights_only=True))
        m.eval(); hold = {}; m.d[-1].register_forward_hook(lambda mod, i, o: hold.__setitem__('f', o)); return m, hold
    def F(m, hold, X):
        out = []
        with torch.no_grad():
            for j in range(0, len(X), 16): m(torch.from_numpy(np.stack(X[j:j + 16]))); out += [h.reshape(24, -1).numpy().astype(np.float16) for h in hold['f']]
        return out
    for e in a.enc.split(','):
        m, hold = net(e); F0 = F(m, hold, [O.norm(X0[j], st1[j]) for j in range(N)]); log(e, 'unpainted features'); R['enc'][e] = {}
        KEEP = {}
        for v in a.variants.split(','):
            Xv = np.load(f'{B}/X_{v}.npy', mmap_mode='r'); Fv = F(m, hold, [O.norm(Xv[j], st1[j]) for j in range(N)]); G = np.full(N, np.nan); OWN = np.full(N, np.nan); GX = np.full(N, np.nan)
            for part in (0, 1):
                acc = O.Acc(24)
                for j in np.flatnonzero(P1 == part):
                    y = Y[j].ravel(); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 1), a.px, rng)], 1); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 0), a.px, rng)], 0)
                w = acc.lda()
                for j in range(N):
                    y = Y[j].ravel(); mk = y != 255; g = O.auc((w @ Fv[j].astype(np.float32))[mk], y[mk]) - O.auc((w @ F0[j].astype(np.float32))[mk], y[mk])
                    if P1[j] != part:
                        G[j] = g
                        if v != 'L' and 'L' in KEEP: GX[j] = O.auc((w @ KEEP['L'][j].astype(np.float32))[mk], y[mk]) - O.auc((w @ F0[j].astype(np.float32))[mk], y[mk])
                    else: OWN[j] = g
            R['enc'][e][v] = dict(heldout=O.boot(G, pl1), own=O.boot(OWN, pl1), read_on_L=O.boot(GX, pl1), percrop=G.tolist(), percrop_read_on_L=GX.tolist(), part=P1.tolist(), place=[str(x) for x in pl1])
            log(e, v, 'held %+.4f [%+.4f, %+.4f]' % R['enc'][e][v]['heldout'][:3], 'own %+.4f' % R['enc'][e][v]['own'][0], '| read on L %+.4f' % R['enc'][e][v]['read_on_L'][0])
            if v == 'L': KEEP['L'] = Fv
    R['sec'] = time.time() - t0; R['code'] = {f: A.md5f(f'{H}/{f}') for f in ('probe.py', 'observer.py', 'crops.py')}; json.dump(R, open(a.out, 'w'), indent=1); log('wrote', a.out, 'DRY, not a result' if a.dry else '')
if __name__ == '__main__': main()
