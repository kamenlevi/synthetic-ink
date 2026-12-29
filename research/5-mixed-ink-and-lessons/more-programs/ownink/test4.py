"""test4.py: the card's path and the look, with a stand-in net on the processor, answers in the scratchpad"""
import os, sys, glob, json, io, contextlib, numpy as np; sys.path.insert(0, 'LABS/ownink'); import nt3, ntcount3 as C; S = 'TMP'; ex = os.path.exists; os.path.exists = lambda p: True if str(p).endswith('GO.txt') else ex(p); mode = ['clue']; g = np.random.default_rng(0); I = C.picked()[0]; Y = C.blocks(np.load(f'{C.BIG}/real_l.npy')[I]); n = [0]
def fake(*_):
    def net(v):
        b = v[:, :, 16:112, 16:112].reshape(len(v), 16, 12, 8, 12, 8).mean((3, 5)).reshape(len(v), 16, 144).transpose(0, 2, 1).astype(np.float32); f = np.concatenate([b, g.normal(0, 1, (len(v), 144, 44)).astype(np.float32)], 2); k = n[0]; n[0] += len(v)
        if mode[0] == 'clue' and k < len(Y): f[:, :, 16:60] += .12 * (Y[k:k + len(v)] == 1)[..., None]          # a weak clue spread over many numbers: 238 strokes find it better than 38
        if mode[0] == 'none': f = g.normal(0, 1, f.shape).astype(np.float32)          # nothing but noise
        return v[:, 8, 16:112, 16:112].astype(np.float32), f.reshape(len(v), 12, 12, 60).repeat(2, 1).repeat(2, 2)          # as the net gives them: [n, 96, 96] and [n, 24, 24, numbers]
    return net, lambda: 0.
nt3.net_of = fake
for m, want in (('clue', 'DONE'), ('none', 'HOPELESS')):
    mode[0] = m; n[0] = 0; d = f'{S}/t5_{m}_{os.getpid()}'; o = io.StringIO()
    with contextlib.redirect_stdout(o): nt3.card(500, 'soft', d)
    t = o.getvalue(); f = glob.glob(d + '/*.npz'); r = [np.load(q)['f'] for q in sorted(glob.glob(d + '/real_*.npz'))]; print('PASS' if want in t and len(np.concatenate(r)) == len(I) else 'RED', m, [q for q in t.split('\n') if 'LOOK' in q or 'HOPE' in q or 'NT3' in q], len(f), 'files')
    if m == 'clue': V = np.load(f'{C.BIG}/both_low.npy', mmap_mode='r'); a = np.load(d + '/both_low_0140.npz')['p']; b = V[149, 8, 16:112, 16:112].reshape(12, 8, 12, 8).mean((1, 3)).ravel(); print('PASS' if np.abs(a[9] - b).max() < .1 and not ex(d + '/both_low_0150.npz') else 'RED', 'host 149 is the last one read'); V = np.load(f'{C.BIG}/real.npy', mmap_mode='r'); a = np.concatenate([np.load(q)['p'] for q in sorted(glob.glob(d + '/real_*.npz'))]); print('PASS' if all(np.abs(a[j] - V[I[j], 8, 16:112, 16:112].reshape(12, 8, 12, 8).mean((1, 3)).ravel()).max() < .1 for j in (0, 77, 333, 607)) else 'RED', 'real rows sit at the picked strokes')
