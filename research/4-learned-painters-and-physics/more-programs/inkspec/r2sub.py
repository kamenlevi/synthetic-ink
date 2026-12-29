"""lab inkspec r2sub.py: the checker's note 1 on R2: 'measure' (no reader, all 120 letters: does 'ar' meet the check's two bars?) | 'print' (ar and ba once more without the letters that miss them; a print beside the word)"""
import sys, time; from build2 import *; from score2 import band
if sys.argv[1] == 'measure':
    S, J = letters(); R = []; h = lambda x, k: (x - HB_(x, 8.))[k][:, 4:14].ravel()
    for i in J: L, N, F, G2 = get(S, i); sd = S.sd[i]; k = (sd <= 0) & BOX; w = fadew(sd); a, o, t = put(N, moved(L, k, F), w), put(N, L, w), put(N, F, w); R.append((i, band(a, k) / band(t, k), np.corrcoef(h(a, k), h(o, k))[0, 1], band(o, k) / band(t, k)))
    np.save(f'{ME}/out/R2_CHECK120.npy', np.array(R)); print('done', len(R), round(time.process_time()), 's')
else:
    import io, contextlib, score2 as Z; c = np.load(f'{ME}/out/R2_CHECK120.npy'); bad = set(c[(abs(c[:, 1] - 1) >= .05) | (c[:, 2] <= .8), 0].astype(int)); z = [np.load(f'{ME}/out/R2_{p}.npz') for p in range(12)]; idx = np.concatenate([q['idx'] for q in z]); keep = ~np.isin(idx, list(bad)); r = np.concatenate([q['r'] for q in z], 1)[:, keep]; pl = np.concatenate([q['place'] for q in z])[keep]; print('letters that miss the check', len(bad), '| ink over bare strength, median', round(float(np.median(c[:, 3])), 2)); o = io.StringIO()
    with contextlib.redirect_stdout(o): Z.words(r, [str(x) for x in z[0]['names']], pl)
    print('without them:'); [print(l) for l in o.getvalue().splitlines() if l.startswith(('letters', '  ar', '  ba', '  s'))]
