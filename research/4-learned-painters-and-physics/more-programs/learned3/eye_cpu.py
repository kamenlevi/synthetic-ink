"""lab learned3 eye_cpu.py: EYEv2's stored networks score the same letters again on the PROCESSOR (the judge 05:34:09: once, before anyone quotes 76 % / 68 %). Writes big/EYEv2cpu_*, prints the largest gap to the card's scores. Nothing is trained"""
import sys, time; H3 = 'LABS/learned3'; sys.argv = ['x', 'none']; sys.path.insert(0, f'{H3}/code'); sys.path.insert(0, 'LABS/match/code'); src = open(f'{H3}/code/eye.py').read().split("if __name__")[0]; exec(src); assert DEV == 'cpu'
from base import Side, core; import wide
for side in 'AB':
    S = Side(side); P = wide.paper(side); A = np.load(S.fn, mmap_mode='r')
    for half in '01':
        t = time.time(); M = Eye(); M.load_state_dict(torch.load(f'{H3}/big/EYEv2_{side}_{half}_0.pt', map_location='cpu')); M.eval(); z = np.load(f'{H3}/big/EYEv2_{side}_{half}_0.npz'); O = np.stack([score(M, np.concatenate([A[i][:4], P[i][None]])[:, :, c, c].astype(np.float32), np.broadcast_to(core(S.sd[i])[c, c], (5, 96, 96)).copy()) for i in z['idx']]); np.savez(f'{H3}/big/EYEv2cpu_{side}_{half}_0.npz', idx=z['idx'], s=O, place=z['place']); d = np.abs(O - z['s']); print(f'{side} {half}: {len(O)} letters x 5; largest gap card to processor {d.max():.5f}, over .01: {(d > .01).sum()} of {d.size}; spread of the scores {z["s"].std():.3f} | {time.time() - t:.0f} s', flush=True)
for side in 'AB': read(side, 'v2cpu')
