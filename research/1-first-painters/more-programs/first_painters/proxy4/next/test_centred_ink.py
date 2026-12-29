""""""
import sys, os, json, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import centred_ink as CI, centred3 as C3, label3b as LB, edges3d as E; A = CI.A
A.md5f(C3.__file__) == 'a35faPLACE_B348c8e3858ac43d85ad15788' or CI.stop('centred3 is not a35faPLACE_B'); cg, px, a2, run = A.frozen(); got = []; sm0 = px.smooth
class Got(Exception): pass
def hook(q):
    if q.shape == (E.T, E.T): got.append(np.array(q)); raise Got
    return sm0(q)
px.smooth = hook; pk, sp, w, seal, allow = sys.argv[1:6]; sys.argv = ['centred3', pk, sp, w, seal, allow, 'TMP', '--device', 'cpu', '--dry']
try: C3.main()
except Got: pass
px.smooth = sm0; c0 = got[0]
import torch; P = {f: E.cg5.Pack(pk, f, 'train') for f in (0, 1)}; SP = json.load(open(sp)); W = [(f, k) for f, Q in P.items() for k in range(len(Q.names)) if Q.w[k]['sample'] == 'PHerc0814' and Q.names[k] in SP['cells']['1A']['train']]; rng = np.random.default_rng(9301); W = [W[i] for i in rng.permutation(len(W))]; W = [q for q in W if np.asarray(P[q[0]].pap[q[1]]).astype(bool)[E.O0:E.O0 + E.T, E.O0:E.O0 + E.T].mean() > .6]
f, k = W[0]; V = np.array(P[f].sv[k]); Pp = np.asarray(P[f].pap[k]).astype(bool); v = V[:, E.O0:E.O0 + E.T, E.O0:E.O0 + E.T]; st = LB.scale(V, Pp); Z = json.load(open(seal)); n = list(Z['weights'])[0]
E.T3.stem3.add(px, a2); E.T3.stem3.full_precision(); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{w}/{n}.pt', map_location='cpu')); m = m.eval(); mine = np.nan_to_num(CI.centred_map(m, v, st, 64, E.T, 'cpu'))
print(f'(5) centred_map vs centred3 a35faPLACE_B, window {P[f].names[k]}, reader {n}: byte-equal {bool(np.array_equal(mine, c0))}, largest difference {float(np.abs(mine - c0).max()):.3g}, blocks {int((mine != 0).sum() // 256)}')
