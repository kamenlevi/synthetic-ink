"""lab halo TODAY-MM, report-only PER SCROLL lines (the painter lab 12:40 asks every line per scroll, 0814 and 0139 apart). Same statistics as today_mm.py analyse
(places redrawn, 2,000 draws; each letter once), seed 7891; halo 2-8 and halo 8-14, the fit_paintv masks and the ONE mask (al & bl). Words here are report-only.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC, today_mm as TM
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
def P(*x): print(*x, flush=True); T.append(' '.join(map(str, x)))
for pair in sys.argv[2:]:
    h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell']); J['cells'][c] = C = {}
    for sc in sorted(set(Z['scroll'].tolist())):
        sel = Z['scroll'] == sc
        for fi in (4, 5):
            for lab, (r, b, t) in (('fit_paintv masks', (Z['REAL'], Z['BLANK'], X['TODAY_bl'])), ('ONE mask al & bl', (X['REAL_m'], X['BLANK_m'], X['TODAY_m']))):
                r, b, t = r[:, fi], b[:, fi], t[:, fi]; ok = sel & ~np.isnan(r) & ~np.isnan(b) & ~np.isnan(t); key = f'{sc} | {HC.NAMES[fi]} | {lab}'
                if ok.sum() < 10: P(f'  {c} {key}: {ok.sum()} letters, too few'); C[key] = dict(n=int(ok.sum())); continue
                W = HC.draws(Z['place'][ok], 2000, 7891); S = {k: HC.wstats(v[ok][:, None], W) for k, v in (('R', r), ('B', b), ('T', t))}; vR, vB, vT = S['R'][1], S['B'][1], S['T'][1]
                o = dict(n=int(ok.sum()), places=int(len(np.unique(Z['place'][ok]))), excess_REAL=HC.ci(HC.ssq(vR - vB)), excess_TODAY=HC.ci(HC.ssq(vT - vB)), delta=HC.ci(vR - vT), s=HC.ci(HC.ssq(vR - vT)), mean_REAL=HC.ci(S['R'][0] - S['B'][0]), mean_TODAY=HC.ci(S['T'][0] - S['B'][0]))
                o['word_report_only'] = TM.word(o['delta'], o['excess_REAL'][0], o['s'][2]); C[key] = o
                P(f'  {c} {key}: n {o["n"]} on {o["places"]} places | spread beyond BLANK: REAL {g(o["excess_REAL"])}, TODAY {g(o["excess_TODAY"])} | Delta {g(o["delta"])} | mean beyond BLANK: REAL {g(o["mean_REAL"])}, TODAY {g(o["mean_TODAY"])} | {o["word_report_only"]}')
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
