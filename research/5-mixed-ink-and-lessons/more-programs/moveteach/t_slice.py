"""t_slice.py (lab moveteach): does the trainer's own call give the processor's answer on this Mac's card? own.py line 164 (and r0211.py line 51) feed the 3D stem SLICES of a batch, stem(x[j:j+8, None]); lab speed (22 Dec 08:06:22) warns that convolutions of slices can be wrong on M5 chips. A dry run that compares the card with itself can't see a fault that is the same every time.
Public training crops only (start 511, steps 0 to 5, 96 crops = one batch of mine), reader PUB 511. No letter of Paris 4, no score.
  cpu    the reference: stem output of all 96 crops, body output, loss and gradients of one training step on 32 of them -> out/SLICE_CPU.pt
  mps    the same on the card: slices as in the trainer, slices copied first, and one step -> out/SLICE.txt"""
import os, sys, time; sys.path[:0] = ['LABS/loop0211/code', 'LABS/scale128/code']
import numpy as np, torch, torch.nn.functional as F_, own as O, wallreal as W; H = 'LABS/moveteach/out'; t0 = time.time(); torch.set_num_threads(1)
S = O.Stream('DISK/LAB_LOOP_streams', 511); B = [S.at(k) for k in range(6)]; X, Y = np.concatenate([b[0] for b in B]), np.concatenate([b[1] for b in B]); m = W.load(W.net_of(), 'PUB', 511); m.train(); J = list(range(16)) + list(range(40, 56))


def loss_of(u, y, s=.05):
    ink, bl = (y == 1).float(), (y == 0).float(); l = F_.binary_cross_entropy_with_logits(u, ink * (1 - s) + (1 - ink) * s, reduction='none'); return .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)


def step(m, h, y):
    m.zero_grad(set_to_none=True); u = m.body(h); l = loss_of(u, y); l.backward(); return u.detach().cpu(), float(l), {k: p.grad.detach().cpu() for k, p in m.body.named_parameters()}


if sys.argv[1] == 'cpu':
    with torch.no_grad(): h = torch.cat([m.stem(torch.from_numpy(X[i:i + 1])[:, None]) for i in range(96)])
    u, l, g = step(m, h[J], torch.from_numpy(Y[J])); torch.save(dict(h=h, u=u, l=l, g=g), f'{H}/SLICE_CPU.pt'); print('reference made', tuple(h.shape), f'loss {l:.6f}', W.clock())
else:
    R = torch.load(f'{H}/SLICE_CPU.pt', weights_only=True); x, y = torch.from_numpy(X).to('mps'), torch.from_numpy(Y).to('mps'); m.to('mps'); sd = float(R['h'].std()); out = [f'torch {torch.__version__}; largest gap to the processor, in units of the spread of the right answer']; gap = lambda a, b, s: float((a - b).abs().max()) / s
    with torch.no_grad():
        for name, f in (('slices as in the trainer', lambda j: x[j:j + 8, None]), ('slices copied first', lambda j: x[j:j + 8, None].contiguous().clone())):
            for again in (1, 2): h = torch.cat([m.stem(f(j)) for j in range(0, 96, 8)]); c = h.cpu(); out.append(f'stem, {name}, time {again}: ' + ' '.join(f'{gap(c[j:j + 8], R["h"][j:j + 8], sd):.1e}' for j in range(0, 96, 8)))
            if name.startswith('slices as'): keep = h
    j = torch.tensor(J, device='mps'); u, l, g = step(m, keep[j], y[j]); out += [f'one training step: output {gap(u, R["u"], float(R["u"].std())):.1e}, loss {l:.6f} against {R["l"]:.6f}', 'gradients, largest gap over all layers: ' + f'{max(gap(g[k], R["g"][k], float(R["g"][k].abs().max()) + 1e-12) for k in g):.1e}']; worst = max(gap(keep.cpu(), R['h'], sd), gap(u, R['u'], float(R['u'].std())), max(gap(g[k], R['g'][k], float(R['g'][k].abs().max()) + 1e-12) for k in g)); out.append(f'WORD: {"THE CARD TRAINS RIGHT" if worst < 1e-2 else "THE CARD IS WRONG IN THIS CALL"} (worst {worst:.1e}, bar 1e-2) {time.time() - t0:.0f} s'); open(f'{H}/SLICE.txt', 'a').write('\n'.join(out) + '\n'); print('\n'.join(out)); sys.exit(0 if worst < 1e-2 else 1)
