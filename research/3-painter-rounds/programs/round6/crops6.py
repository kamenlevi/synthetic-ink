"""crops6.py: round 6's painted crops for the painter lab's T0, which takes any crops it is given (the painter lab 22 Dec 00:52:14). crops_loop.py 9a8d64a3 drops a letter wider than 88 px; whole strokes are mostly wider. Here a crop is what the trainer sees: the middle 128 px of the painted tile, with
ALL painted strokes of that view as the letter mask K. Same half, place set, host check, empty-scan rule and fields as crops_loop.py (its own functions are used). 'bare' = the teacher's bare papyrus outside this view's paint reach. A view with no letter (r6bare's view 2, sign -1) is left out, as there.
"""
import sys, os, json, importlib.util as iu
CL_ = 'LABS/diverse_v3/v4/r1/code'; sys.path.insert(0, CL_); import crops_loop as CL; import numpy as np; from scipy import ndimage as ndi
CL.md5f(f'{CL_}/crops_loop.py') == '9a8d64a33479c5348713f51ed3c6a3d0' or CL.stop('crops_loop.py md5')
def check(P, z, e, k, i):
    """what T0 can't see in a crop file: the trainer's crops are the logged ones, labels lie where they should, every letter is painted, an empty view is empty"""
    c = (slice(16, 144),) * 2; st = P.pool.st[P.pool.ix[str(e['w'])]]; no = lambda x: CL.stop(f'pair {k} {i}: {x}')
    for v, (K, S, u, E, sg, ID) in enumerate(((e['Ka'], e['Sa'], e['ua'], e['Ea'], e['s'], e['ID']), (e['Kb'], e['Sb'], e['ub'], e['Eb'], e['sb'], e.get('ID1', e['ID'])))):
        l = np.asarray(z[2 + v]); K, S, u = np.asarray(K, bool), np.asarray(S, bool), np.asarray(u); np.array_equal(np.asarray(z[v]), (u[(slice(None),) + c].astype(np.float32) - st[0]) / st[1]) or no('the crop is not the logged picture')
        ((l == 1) & ~K[c]).any() and no('ink label off the strokes'); ((l == 0) & S[c]).any() and no('blank label on paint'); np.array_equal(u[:, ~S], np.asarray(e['B'])[:, ~S]) or no('paint outside its reach')
        if sg < 0: (np.array_equal(u, e['B']) and not (l == 1).any()) or no('a view without letters is painted or labelled ink')
        else: all(np.abs(E[:, K & (ID == g)]).max() > 0 for g in np.unique(ID[K])) or no('a letter without paint')
def paint(half, which, ver, k0, k1, out, P=None):          # P: a painter already built for this side (tests only), so no second build is needed
    which == 'LOOP' or CL.stop('LOOP places only'); CL.allow_final(which); V = json.load(open(ver)); side = CL.SIDE[half]; T = CL.table(); CL.md5f(V['dir'] + '/dv.py') == V['dv_md5'] and CL.md5f(V['dials'][side]) == V['dials_md5'][side] or CL.stop('version md5')
    sys.path.insert(0, V['dir']); a = sys.argv; sys.argv = [a[0]]; import dv, dv_measure as DM; sys.argv = a; os.path.dirname(os.path.abspath(dv.__file__)) == os.path.realpath(V['dir']) or CL.stop('wrong dv.py imported')
    P = P or DM.Painter(side, V['dials'][side]); P.Don = dict(dv.OFF, **json.load(open(V['dials'][side]))['dials']); P.set('D'); Q = CL.Pack(); D = {k: [] for k in ('X', 'K', 'bare', 'other', 'win', 'place', 'k', 'pair', 'view', 'comp', 'tr')}; n = dict(wrong_half=0, other_set=0, no_letter=0, under_100=0, empty_scan=0); cache = {}; c = (slice(16, 144),) * 2
    for k in range(k0, k1):
        for i in (0, 1):
            P.X15.LOG = []; z = P.pool.duo(np.random.default_rng([P.sm, 8686, k, i])); (e,), P.X15.LOG = P.X15.LOG, None; check(P, z, e, k, i); w = str(e['w']); r = T.get(w)          # = P.pair(k, i), with the crops and labels the trainer gets
            if r is None or r[0] != half: n['wrong_half'] += 1; continue
            if r[2] != which: n['other_set'] += 1; continue
            if w not in cache:
                if len(cache) > 40: cache.pop(next(iter(cache)))
                v, t, pap = Q.win(w); ink = t >= 128; cache[w] = (v, ndi.binary_dilation(ndi.binary_closing(ink, iterations=3) & ink, iterations=3), (t < 64) & pap, pap)
            v, tink, tb, pap = cache[w]; ty, tx = e['tyx']; sl = (slice(ty, ty + 160), slice(tx, tx + 160)); np.array_equal(v[(slice(None),) + sl], np.asarray(e['B'])) or CL.stop(f'host tile differs {k} {i}')
            for vw, K, S, u, sg in (('a', e['Ka'], e['Sa'], e['ua'], e['s']), ('b', e['Kb'], e['Sb'], e['ub'], e['sb'])):
                if sg is None or sg < 0: n['no_letter'] += 1; continue
                K = np.asarray(K, bool) & pap[sl]; K = K[c]; u = np.asarray(u); empty = (u == 0).mean(0)[c]
                if K.sum() < 100: n['under_100'] += 1; continue
                if empty[K].mean() >= .01: n['empty_scan'] += 1; continue
                d = e['dv']
                for key, x in (('X', u[(slice(None),) + c]), ('K', K), ('bare', (tb[sl] & ~np.asarray(S, bool))[c]), ('other', tink[sl][c]), ('win', w), ('place', r[1]), ('k', k), ('pair', i), ('view', vw), ('comp', int(P.comp[d['ia'] if vw == 'a' else d['jb']])), ('tr', d['tra'] if vw == 'a' else d['trb'])): D[key].append(np.array(x) if key in ('X', 'K', 'bare', 'other') else x)
        if k % 100 == 99: print('k', k, len(D['X']), n, flush=True)
    print(n); CL.save(out, D)
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or CL.stop('nice >= 15'); a = sys.argv[1:]; len(a) == 6 or sys.exit(__doc__); os.path.exists(a[-1]) and CL.stop('exists: ' + a[-1]); paint(a[0], a[1], a[2], int(a[3]), int(a[4]), a[5])
