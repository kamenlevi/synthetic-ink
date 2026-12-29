"""lab sim2 audit of the surprising probe line (R81 / R71: paint gains below 0, even on the fitted part). Report-only, prints only.
Question: does the frozen real-ink reader's feature map already separate the letter's spot from the blank px around it on BARE papyrus (own-spot memory or a place cue), so that the
probe's direction is mostly 'place' and paint only disturbs it? For one encoder and variant L (or H): fit the probe exactly as probe.py (painted ink px vs blank px, one part of the places),
then on the OTHER part print the mean AUC per crop of (a) the painted crop, (b) the same crop bare, (c) the bare crop with the labels turned 180 deg (a spot that is not the letter's).
"""
import os, sys, argparse, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import observer as O, probe as PB
ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('enc'); ap.add_argument('v'); ap.add_argument('--n', type=int, default=160); a = ap.parse_args()
import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2))); import crops as K; px, a2 = K.frozen(); A = K.A
B = a.bank; cell = os.path.basename(B.rstrip('/'))[-2:]; m1 = np.load(f'{B}/meta1.npz'); N = min(a.n, len(m1['place'])); st1, pl1 = m1['st'][:N], m1['place'][:N]
Y = np.load(f'{B}/Y.npy', mmap_mode='r')[:N]; X0 = np.load(f'{B}/X0.npy', mmap_mode='r')[:N]; Xv = np.load(f'{B}/X_{a.v}.npy', mmap_mode='r')[:N]
part_of = O.split(m1['place']); P1 = np.array([part_of[p] for p in pl1]); rng = np.random.default_rng(9917)
m = px.build_net(a2.NETS['S'])
if a.enc == 'RAND':
    torch.manual_seed(9917); m = px.build_net(a2.NETS['S'])
    for b in m.modules():
        if isinstance(b, torch.nn.BatchNorm2d): b.reset_running_stats(); b.momentum = None
    m.train()
    with torch.no_grad():
        for j in range(0, min(64, N), 16): m(torch.from_numpy(np.stack([O.norm(X0[i], st1[i]) for i in range(j, min(j + 16, N))])))
else:
    s = int(a.enc[1:]); f = f'{PB.G4}/G4__R__{cell}__s{s}.pt'; assert (cell, s) in PB.RMD5 and A.md5f(f) == PB.RMD5[cell, s], 'REFUSED'; m.load_state_dict(torch.load(f, map_location='cpu', weights_only=True))
m.eval(); hold = {}; m.d[-1].register_forward_hook(lambda mod, i, o: hold.__setitem__('f', o))
def F(X):
    out = []
    with torch.no_grad():
        for j in range(0, len(X), 16): m(torch.from_numpy(np.stack(X[j:j + 16]))); out += [h.reshape(24, -1).numpy().astype(np.float32) for h in hold['f']]
    return out
F0 = F([O.norm(X0[j], st1[j]) for j in range(N)]); Fv = F([O.norm(Xv[j], st1[j]) for j in range(N)])
for part in (0, 1):
    acc = O.Acc(24)
    for j in np.flatnonzero(P1 == part): y = Y[j].ravel(); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 1), 1500, rng)], 1); acc.add(Fv[j][:, O.sub(np.flatnonzero(y == 0), 1500, rng)], 0)
    w = acc.lda(); R = []
    for j in np.flatnonzero(P1 != part):
        y = Y[j].ravel(); yr = np.rot90(Y[j], 2).ravel(); mk, mr = y != 255, yr != 255; sp, s0 = w @ Fv[j], w @ F0[j]
        R.append((O.auc(sp[mk], y[mk]), O.auc(s0[mk], y[mk]), O.auc(s0[mr], yr[mr])))
    R = np.array(R); print(f'{cell} {a.enc} {a.v} fitted on part {part}, read on {len(R)} crops of the other part: AUC painted {np.nanmean(R[:, 0]):.4f} | bare {np.nanmean(R[:, 1]):.4f} | bare, labels turned 180 deg {np.nanmean(R[:, 2]):.4f} | gain {np.nanmean(R[:, 0] - R[:, 1]):+.4f}', flush=True)
