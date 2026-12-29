"""NEAR-BARE PATCH, scores and the one reading (skeptic's control). Is it the letter, or the papyrus that came along with it?
DECIDES        INK BEYOND ITS PAPYRUS = tgtink - tgtnear: the real letter's patch against bare papyrus of the same outline from right beside it, both pasted at the same target. tgtink is taken from the SAVED scores of the one reading; only tgtnear, bare papyrus, is new: no real letter is scored again.
BESIDE         PAPYRUS ALONE = tgtnear - tgtfill; the filed ink line on the same letters; the 33 windows alone; both lines for the real-label readers.
proof3d.score does the scoring, unchanged, on the near list with its version list cut to the one pasted patch; proof3d.table / est do the statistics ('places', 97.5 % ends).
  near3d.py score PACK NEAR.npz SPLIT3 WEIGHTS SEAL.json OUT --device D [--dev DEVLIST.json] [--go F] [--limit N] [--dry]
  near3d.py read NEAR.npz OLD_P NEW_P OLD_R NEW_R RESULT.json      once"""
import argparse, glob, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P3; I = 'INK AWAY FROM PLACE'; ink, fill = P3.VER.index('tgtink'), P3.VER.index('tgtfill')
def merged(near, old, new):
    """{line: {cell: {seed: scores}}} on the letters that have a near spot"""
    B = np.load(near); md = P3.A.md5f(near); R = {k: {} for k in ('ink', 'pap', 'filed')}; fs = sorted(glob.glob(f'{old}/PROOF__*.npz'))
    for f in fs:
        n = os.path.basename(f); a, b = dict(np.load(f)), dict(np.load(f'{new}/{n}')); ma, mb = (json.loads(str(q['meta'])) for q in (a, b)); (ma['weights'], ma['scorer'], ma['pairs'], mb['pairs'], ma['dry']) == (mb['weights'], mb['scorer'], str(B['pairs']), md, mb['dry']) or P3.stop(f'{n}: other weight, code or list'); at = {int(q): i for i, q in enumerate(a['letter'])}; i = np.array([at[int(B['base'][q])] for q in b['letter']]); assert (a['comp'][i] == b['comp']).all() and (a['b'][i] == b['b']).all() and b['X'].shape[0] == 1; c, s = n.split('__')[3], int(n.split('__s')[1][:-4])
        for k, u, v in (('ink', a['X'][ink, i], b['X'][0]), ('pap', b['X'][0], a['X'][fill, i]), ('filed', a['X'][ink, i], a['X'][fill, i])): X = np.zeros((len(P3.VER), len(i))); X[ink], X[fill] = u, v; R[k].setdefault(c, {})[s] = dict(X=X, b=b['b'], comp=b['comp'], set=b['set'], same=b['same'])
    return R
def read(near, op, np_, or_, nr, res):
    os.path.exists(res) and P3.stop('read once'); O = {}; print(f'NEAR-BARE PATCH CONTROL, real 0814 letters moved away from their place; 97.5 % ends. {P3.TAG}')
    for who, o, n in (('paint-trained', op, np_), ('real-label', or_, nr)):
        M = merged(near, o, n)
        for k, t in (('ink', 'INK BEYOND ITS PAPYRUS (letter patch - near bare patch)'), ('pap', 'PAPYRUS ALONE (near bare patch - bare patch)'), ('filed', 'the filed ink line on the same letters')):
            for kw, tt in (({}, ''), (dict(sets=['SEL']), ', 33 windows alone')): p, N, D = P3.table(M[k], I, **kw); z = P3.est(N, D); O[who + ' ' + k + tt] = z[:3]; print(f"  {'DECIDES ' if (who[0], k, tt) == ('p', 'ink', '') else ''}{who}: {t}{tt}: {int(N.sum())} letters, {len(p)} places ({z[2]:.1f} effective): {P3.ln(z)}")
    i, p = O['paint-trained ink'], O['paint-trained pap']; w = 'THE LETTER ITSELF CARRIES IT: beyond bare papyrus from right beside it' if i[0] - i[1] > 0 else 'PAPYRUS THAT CAME ALONG' if p[0] - p[1] > 0 else "CAN'T TELL whether ink or papyrus"; print(f'  WORD: {w}. Not excluded either way: papyrus features exactly under the outline that also made the teacher model draw it.'); json.dump(dict(lines=O, word=w, code=P3.A.md5f(os.path.abspath(__file__))), open(res, 'w'), indent=1)
if __name__ == '__main__':
    if sys.argv[1] == 'score': P3.VER = ['tgtfill']; p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'pairs', 'split', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--dev'); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); P3.score(p.parse_args())
    elif sys.argv[1] == 'read': read(*sys.argv[2:8])
    else: P3.stop('unknown command')
