"""lab learned4 tospec.py: our paint in lab inkspec's file format (paintcheck.py). No reader, chooses nothing.

       l4       the painted 80 letters of the reading, host = their bare spots (their real ink is not opened) -> out/SPEC_l4.npz, SPEC_l4lin.npz"""
import sys, os, time; AV = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, torch, gen4c as G, paint4c as P; from base import Side; c = G.c
def put(host, x): o = host.copy(); o[:, :, c, c] = np.where(host[:, :, c, c] == 0, 0, x); return o
def save(f, S, J, host, ink, bare): np.savez(f'{L4}/out/{f}.npz', host=host, ink=put(host, ink), bare=put(host, bare), sd=np.stack([S.sd[i] for i in J]).astype(np.float32), place=S.place[J].astype(str)); print(f, len(J), 'strokes,', len(set(S.place[J])), 'places', flush=True)
def lin(n):
    t = time.time(); S = Side('A'); A = np.load(S.fn, mmap_mode='r'); g = np.random.default_rng(972230); u = g.permutation(np.unique(S.place)); J = np.array([int(g.choice(np.flatnonzero(S.place == p))) for p in u])[:int(n)]; M = G.Net(); M.load_state_dict(torch.load(f'{L4}/big/T_cardlin.pt')['M']); net = P.alone(M); H = np.stack([A[i, 1] for i in J]); O = {1.: [], 0.: []}
    for k in range(0, len(J), 4):
        j = J[k:k + 4]; R, K = (torch.from_numpy(v) for v in G.region(np.stack([S.sd[i][c, c] for i in j]))); x = torch.from_numpy((H[k:k + 4][:, :, c, c].astype(np.float32) - G.MU) / G.SD); z = torch.randn(x.shape, generator=torch.Generator().manual_seed(972231 + k))
        for w in O: O[w].append(np.clip(np.rint(P.fill(net, x, R, K, torch.full((len(j),), w), z, 60, 'two').numpy() * G.SD + G.MU), 1, 255).astype(np.uint8))
    save('SPEC_lin', S, J, H, np.concatenate(O[1.]), np.concatenate(O[0.])); print(f'{time.time() - t:.0f} s')
def l4():
    S = Side('B'); A = np.load(S.fn, mmap_mode='r'); Z = np.load(f'{L4}/big/G4PC_B_0_0.npz'); J = Z['idx']; H = np.stack([A[i, 1] for i in J]); save('SPEC_l4', S, J, H, Z['ink'], Z['bare']); save('SPEC_l4lin', S, J, H, Z['lin'], Z['lin_t'])
if __name__ == '__main__': dict(lin=lambda: lin(AV[1]), l4=l4)[AV[0]]()
