"""
Prints: untouched from 6 px outside the outline, layers 17, ink and twin differ inside, black px, near-copies (outlines over .9 overlap, equal crops)."""
import sys, numpy as np
KEEP = 'LABS/checks/work/ext2b/million/P4A_KEEP.txt'
allowed = lambda f=KEEP: {l.split()[0] for l in open(f) if l.strip() and not l.startswith('#')}
def names(it, f=KEEP): a = allowed(f); s = set(map(str, it)) - {''}; bad = sorted(s - a); print(f'windows named {len(s)}, outside the allowed list {len(bad)}', bad[:5]); return not bad
def crops(f, n=None):
    z = np.load(f, allow_pickle=False); print({k: z[k].shape for k in z.files}); H, I, B, D = (z[k][:n] for k in ('host', 'ink', 'bare', 'sd')); far = np.broadcast_to((D >= 6)[:, None], H.shape); K = D <= 0; ok = []
    say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); say('17 layers, whole grey levels', H.shape[1:] == (17, 128, 128) and H.dtype == I.dtype == B.dtype == np.uint8); say('untouched from 6 px outside on, ink and twin', (I[far] == H[far]).all() and (B[far] == H[far]).all())
    same = np.array([(i[:, k] == b[:, k]).mean() for i, b, k in zip(I, B, K)]); say(f'ink and twin differ inside the outline (most equal px {same.max():.0%})', same.max() < .3); he = np.array([(i[:, k] == h[:, k]).mean() for i, h, k in zip(I, H, K)]); say(f'the ink is not the host left as it was (most equal px {he.max():.0%})', he.max() < .3); say('no black px inside where the host has none', not ((I == 0) & (H > 0)).any() and not ((B == 0) & (H > 0)).any())
    say('no letter twice', len({i[:, k].tobytes() for i, k in zip(I, K)}) == len(I)); F = K.reshape(len(K), -1)[:400].astype(np.float32); c = F @ F.T; u = F.sum(1); o = c / (u[:, None] + u[None] - c); np.fill_diagonal(o, 0); say(f'outlines: largest overlap of two {o.max():.2f}', o.max() < .9); w = [q for k in z.files if 'win' in k for q in np.unique(z[k][:n].astype(str))]; say('every window named is allowed', bool(w) and names(w)); print(sum(ok), 'of', len(ok), 'PASS'); return all(ok)
if __name__ == '__main__': sys.exit(0 if (names([l.strip() for l in sys.stdin], sys.argv[2] if len(sys.argv) > 2 else KEEP) if sys.argv[1] == 'names' else crops(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)) else 1)
