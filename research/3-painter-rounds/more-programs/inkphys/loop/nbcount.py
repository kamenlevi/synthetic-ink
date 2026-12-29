"""lab inkphys loop/nbcount.py: how many painted crops carry painted NEIGHBOUR ink that crops_loop.py 9a8d64a3 does not mask, within 20 px of the letter (the judge 11:33:27 B). Masks only: it replays the painter's own draws and reads its own neighbour record; no score, no real letter, no grey value is printed.
Counted per painted letter: a painted neighbour's own ink pixels that are NOT in the crop's 'other ink' mask and lie within 20 px of the letter, inside the 96 px crop.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from crops_loop import *
def main(half, ver, f, out):
    V = json.load(open(ver)); side = SIDE[half]; md5f(V['dir'] + '/dv.py') == V['dv_md5'] and md5f(V['dials'][side]) == V['dials_md5'][side] or stop('version md5'); T = table()
    z = np.load(f); KS, OT, ks = z['K'].astype(bool), z['other'].astype(bool), list(zip(z['k'].tolist(), z['pair'].tolist(), z['view'].tolist())); wn = z['win'].tolist(); all(T[w][2] == 'LOOP' and T[w][0] == half for w in wn) or stop('not the even places of this half')
    sys.path.insert(0, V['dir']); a = sys.argv; sys.argv = [a[0]]; import dv, dv_measure as DM; sys.argv = a; os.path.dirname(os.path.abspath(dv.__file__)) == os.path.realpath(V['dir']) or stop('wrong dv.py imported')
    P = DM.Painter(side, V['dials'][side]); P.set('D'); R = []; last = None
    for u, (k, i, vw) in enumerate(ks):
        if (k, i) != last: e = P.pair(k, i); last = (k, i)
        str(e['w']) == wn[u] or stop(f'other window {k} {i}'); K = own(np.asarray(e['Ka' if vw == 'a' else 'Kb'], bool)); nb = np.zeros_like(K); [np.logical_or(nb, np.asarray(q[0], bool), out=nb) for q in e['NB']]
        kt, ks_ = np.argwhere(K), np.argwhere(KS[u]); dy, dx = ks_.min(0) - kt.min(0)          # where the 160 px tile lies in the crop: the same letter in both
        def put(m): c = np.zeros((96, 96), bool); q = np.argwhere(m) + (dy, dx); q = q[((q >= 0) & (q < 96)).all(1)]; c[q[:, 0], q[:, 1]] = True; return c
        ok = bool((put(K) & ~KS[u]).sum() <= .02 * K.sum() and not (KS[u] & ~put(K)).any()); n = put(nb); d = cv2.distanceTransform((~KS[u]).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        R.append(dict(k=k, pair=i, view=vw, aligned=ok, neighbour=bool(nb.any()), in_crop=bool(n.any()), unmasked20=int((n & ~OT[u] & ~KS[u] & (d <= 20)).sum()), any20=int((n & (d <= 20)).sum())))
        if u % 300 == 299: print(u + 1, flush=True)
    sh = lambda q: round(float(np.mean([q(r) for r in R])), 4); J = dict(code=md5f(os.path.abspath(__file__)), paint=md5f(f), version=V['name'], half=half, letters=len(R), aligned=sh(lambda r: r['aligned']), with_neighbour=sh(lambda r: r['neighbour']), in_crop=sh(lambda r: r['in_crop']), unmasked_within_20px=sh(lambda r: r['unmasked20'] > 0), rows=R)
    json.dump(J, open(out, 'x')); print({k: v for k, v in J.items() if k != 'rows'}, out, md5f(out))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; os.path.exists(a[-1]) and stop('exists'); main(*a)
