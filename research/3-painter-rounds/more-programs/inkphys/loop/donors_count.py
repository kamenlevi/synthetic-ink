"""the checker's question (c): does any painted letter carry the outline of a real letter this loop scores? Counts only, no score.
1 every painted letter's donor number must be in the painter's own ink stock (ink_0B's item table), whose windows are named by the pack it was cut from; 2 those windows against the loop's Paris 4 windows; 3 a direct test: identical outlines (own component, any of 8 turns / mirrors) between painted and real letters."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
I = np.load('DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz'); it = I['items']; print('cols', I['cols'].tolist(), 'donor letters in the stock', len(np.unique(it[:, 2])))
S = json.load(open('LABS/first_painters/data/cgen5/pack/STORES.json'))['stores']; names = list(S); T = table(); print('stock windows named by the pack:', len(names), 'e.g.', names[:2], names[-1]); print('pack windows that are Paris 4 loop or final windows:', len(set(names) & set(T)), '| starting with P4_:', sum(x.startswith('P4_') for x in names))
def h(K):
    ys, xs = np.nonzero(K); k = K[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; return min(hashlib.md5(np.packbits(a).tobytes() + str(a.shape).encode()).hexdigest() for q in range(4) for a in (np.ascontiguousarray(np.rot90(k, q)), np.ascontiguousarray(np.rot90(k, q)[:, ::-1])))
rd = sys.argv[1] if len(sys.argv) > 1 else 'r1'          # the round's folder
for half in ('P4A', 'P4B'):
    R = {h(k) for x in ('P4A', 'P4B') for k in np.load(f'{rd}/F_REAL_{x}.npz')['K']}
    for v in ('v2', 'v4ro1'):
        f = f'{rd}/F_{v}_{half}.npz'
        z = np.load(f); c = z['comp']; ks = {h(k) for k in z['K']}; print(half, v, 'painted', len(c), 'donors', len(np.unique(c)), '| not in the ink stock:', int((~np.isin(c, it[:, 2])).sum()), '| outline identical to a scored real letter:', len(ks & R))
