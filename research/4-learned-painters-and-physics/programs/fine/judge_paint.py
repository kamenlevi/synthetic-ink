"""lab fine judge_paint.py: the calibrated fine-band judge on YOUR paint (same .npz as for ruler.py: idx, X = painted near-bare spots). It learns to tell real ink from your paint on the same outlines and spots, places held out.
    python -I judge_paint.py feat SIDE my_paint.npz out_prefix [W NW]     -> about .7 s CPU a letter; 300 to 600 random letters are enough to start
    python -I judge_paint.py word out_prefix                              -> uses every out_prefix_[AB]_*.npz
PAIR = share of letters whose real crop is picked over your paint. .50 = can't be told. Yardsticks on ALL letters: bare papyrus .778 [.737, .820], today's paint .773 [.732, .815] (DEEP set, px 6 or more inside). The same letters' bare is printed beside, because a small sample gives a weaker judge.
DONE = PAIR's interval holds .50 while bare on the same letters does not. That says 'this judge can't tell', on this band only. It is necessary, not proof of training value."""
import sys, glob, os; sys.path.insert(0, 'LABS/fine/code'); av = sys.argv[1:]; B = 'LABS/fine/big'; import numpy as np
def feat(s, f, pre, w=0, nw=1):
    from clear2 import feats
    M = dict(np.load(f'{B}/FM_clear{s}.npz')); A = np.load(f'{B}/F_clear{s}.npy', mmap_mode='r'); z = dict(np.load(f)); I = z['idx'][w::nw]; X = z['X'][w::nw]; assert X.shape[1:] == (17, 128, 128) and X.dtype == np.uint8; D = []
    for i, x in zip(I, X): D.append(feats(np.concatenate([np.array(A[i]), x[None]]), M['sd'][i], M['bad'][i])['DEEP'])
    k = np.array([d[0] is not None for d in D]); np.savez(f'{pre}_{s}_{w}.npz', idx=I[k], place=M['place'][I[k]], DEEP=np.stack([np.stack(d) for d, q in zip(D, k) if q])); print(s, w, 'letters', int(k.sum()), 'of', len(k))
def word(pre):
    sys.argv = ['x', 'cal', 'C', 'DEEP']; import judge2 as J; p = [np.load(f) for f in sorted(glob.glob(f'{pre}_[ABS]_*.npz'))]; F = np.concatenate([q['DEEP'] for q in p]); J.place = np.concatenate([q['place'] for q in p]); J.X = {'DEEP': F}; J.N = {'DEEP': np.arange(len(F))}; J.ARM = ['letter', 'near', 'far1', 'far2', 'paint']; print(len(F), 'letters,', len(set(J.place)), 'places'); o = {}
    for a, b, t in (('letter', 'paint', 'real ink against YOUR PAINT'), ('letter', 'near', 'real ink against bare papyrus, same letters'), ('near', 'paint', 'bare papyrus against your paint'), ('far1', 'far2', 'two bare spots (should be .50)')): o[b if a == 'letter' else a] = r = J.duel(a, b, 'DEEP', nb=200, nswap=20); J.say(t, r)
    p, n = o['paint']['pair'], o['near']['pair']; print('WORD:', 'NO WORD: bare papyrus is not told from ink on these letters, take more' if n[1] <= .5 else "THE JUDGE CAN'T TELL YOUR PAINT FROM INK" if p[1] <= .5 <= p[2] else 'TOLD APART')
def test():
    O = 'LABS/fine/out'; feat('A', f'{O}/RT_real.npz', f'{O}/JT_real'); z = np.load(f'{O}/JT_real_A_0.npz'); print('PASS' if np.allclose(z['DEEP'][:, 0], z['DEEP'][:, 4]) else 'FAIL', 'the real letter handed in as paint has the real features'); C = np.load(f'{O}/C_A_0.npz'); j = {int(i): k for k, i in enumerate(C['idx'])}; m = [(n, j[int(i)]) for n, i in enumerate(z['idx']) if int(i) in j]; print('PASS' if len(m) and all(np.allclose(z['DEEP'][n, 0], C['DEEP'][k, 0], atol=1e-4) for n, k in m) else 'FAIL', 'same features as the calibrated run on', len(m), 'letters')
if __name__ == '__main__': dict(feat=lambda: feat(av[1], av[2], av[3], *map(int, av[4:6])), word=lambda: word(av[1]), test=test)[av[0]]()
