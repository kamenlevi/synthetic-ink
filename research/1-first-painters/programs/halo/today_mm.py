"""lab halo follow-up TODAY-MM (report-only; PREREG_TODAY.md): fit_paintv.py measures REAL through al (far() at the real place) but BLANK / TODAY / P1 / P3 / P4
through bl (far() at the bare host, full rings). Here REAL, BLANK and TODAY (today's training paint, built exactly as fit_paintv.py lines 11-12 and 23) are ALSO
measured through ONE mask, ok = al & bl (the same pixels for all three). No painter is fitted, no P1 / P3 / P4 is built, no LIST_ea1 / V2 / reader / GPU.
Letters = exactly those of halo_ctrl.py's npz (fit_paintv's own selection); REAL and BLANK are recomputed and must equal the npz to 1e-9 (else REFUSED).

       today_mm.py analyse OUT.json HALO_NPZ:TODAY_NPZ [...]"""
import argparse, json, os, sys, time
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import halo_ctrl as HC          #
FN, F4 = HC.FN, HC.F4
def measure(a):
    assert HC.md5f(f'{FN}/fit_paintv.py') == HC.FIT_MD5, 'REFUSED: fit_paintv.py is not 099a8457'
    sys.path[:0] = [FN, F4]; import gate4 as G, a3data as A
    Z = dict(np.load(a.npz)); c = str(Z['cell']); cv2.setNumThreads(1); cg5, px, a2, run = A.frozen(); t0 = time.time(); D = A.Data(a.pack, int(c[0]))
    ink = G.Ink(f'{a.ink}/ink_{c}', c, a.pack, D, A.md5f(a.split), False); ink.kind = (1, 0, 0); P = type('P', (), dict(names=D.names))(); w = ink.q0
    print(f'{c}: loaded in {time.time() - t0:.0f} s', flush=True); un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool); cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160])
    O = {k: [] for k in ('TODAY_bl', 'REAL_m', 'BLANK_m', 'TODAY_m', 'n_m')}
    for j, i in enumerate(Z['item']):
        i = int(i); r = ink.I[i]; s, h = P.names[r[3]], P.names[r[6]]; assert s == Z['win'][j] and h == Z['host'][j]; K, M = un(ink.K, i), un(ink.M, i); X, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8])
        sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
        al, bl = HC.far(cut(D.T(s), r[4], r[5]), cut(D.P(s), r[4], r[5]), sd), HC.far(cut(D.T(h), r[7], r[8]), cut(D.P(h), r[7], r[8]), sd); st_s, st_h = px.norm_stats(D, [s])[0], px.norm_stats(D, [h])[0]
        real, blank = HC.num(X, K, sd, al, st_s, w), HC.num(B, K, sd, bl, st_h, w)
        assert np.allclose(real, Z['REAL'][j], atol=1e-9, equal_nan=True) and np.allclose(blank, Z['BLANK'][j], atol=1e-9, equal_nan=True), f'REFUSED: REAL / BLANK differ for item {i}'
        e = np.asarray(ink.D[i] / 128., np.float32); lv = ink.level(i, e); gr = np.random.default_rng([7801, i]); v = ink.V['S'][ink.sc[i]]       # fit_paintv.py lines 11-12, unchanged
        e = e * np.clip(max(v['t'] + v['ts'] * gr.standard_normal(), ink.V['floor']) / lv, 0, 12); y = B.copy(); y[:, M] = np.clip(np.rint(y[:, M].astype(np.float32) + e), 0, 255).astype(np.uint8)   # line 23, TODAY
        ok = al & bl; O['TODAY_bl'].append(HC.num(y, K, sd, bl, st_h, w)); O['n_m'].append(((ok & (sd > 2) & (sd <= 8)).sum(), (ok & (sd >= 16) & (sd <= 34)).sum()))
        with np.errstate(all='ignore'): O['REAL_m'].append(HC.num(X, K, sd, ok, st_s, w)); O['BLANK_m'].append(HC.num(B, K, sd, ok, st_h, w)); O['TODAY_m'].append(HC.num(y, K, sd, ok, st_h, w))
        if (j + 1) % 50 == 0: print(f'  {j + 1} letters, {time.time() - t0:.0f} s', flush=True)
    R = {k: np.array(v) for k, v in O.items()}
    np.savez_compressed(a.out, **R, item=Z['item'], cell=np.array(c), code=np.array(HC.md5f(os.path.abspath(__file__))), halo_ctrl=np.array(HC.md5f(HC.__file__)), npz=np.array(HC.md5f(a.npz)))
    print(f'{c}: {len(Z["item"])} letters; median 2-8 ring px through al & bl {int(np.median(R["n_m"][:, 0]))} (16-34: {int(np.median(R["n_m"][:, 1]))}); {time.time() - t0:.0f} s', flush=True)
def word(d, s_real, s_up):          # PREREG_TODAY.md, filed before any TODAY-MM number
    if d[1] > 0: return 'REAL VARIES MORE THAN TODAY (a varying halo has a basis)'
    if d[2] < 0: return 'TODAY VARIES MORE THAN REAL (no basis)'
    return 'TODAY ALREADY VARIES AS MUCH (no basis)' if s_up <= 0.5 * s_real else "THE SAMPLE CAN'T TELL"
def analyse(a):
    g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; J = dict(code=HC.md5f(os.path.abspath(__file__)), cells={}); T = []
    def P(*x): print(*x, flush=True); T.append(' '.join(map(str, x)))
    for pair in a.pairs:
        h, x = pair.split(':'); Z = dict(np.load(h)); X = dict(np.load(x)); assert (Z['item'] == X['item']).all(); c = str(Z['cell']); J['cells'][c] = C = {}
        P(f'=== {c}: {len(Z["item"])} letters, {len(np.unique(Z["place"]))} places; npz {HC.md5f(h)}, today_mm {HC.md5f(x)}; median 2-8 ring px: al {int(np.median(Z["n_real"][:, 0]))}, bl {int(np.median(Z["n_blank"][:, 0]))}, al & bl {int(np.median(X["n_m"][:, 0]))}')
        for nm, sel in (('all', np.ones(len(Z['item']), bool)), ('FIT', Z['fit']), ('CHECK', ~Z['fit'])):
            for lab, (r, b, t) in (('fit_paintv masks (REAL al, BLANK / TODAY bl)', (Z['REAL'], Z['BLANK'], X['TODAY_bl'])), ('ONE mask al & bl for all', (X['REAL_m'], X['BLANK_m'], X['TODAY_m']))):
                r, b, t = r[:, 4], b[:, 4], t[:, 4]; ok = sel & ~np.isnan(r) & ~np.isnan(b) & ~np.isnan(t)
                if ok.sum() < 10: P(f'  {nm:5s} {lab}: {ok.sum()} letters, too few'); continue
                W = HC.draws(Z['place'][ok], 2000, 7890); S = {k: HC.wstats(v[ok][:, None], W) for k, v in (('R', r), ('B', b), ('T', t))}; vR, vB, vT = S['R'][1], S['B'][1], S['T'][1]
                o = dict(n=int(ok.sum()), places=int(len(np.unique(Z['place'][ok]))), sd_REAL=HC.ci(np.sqrt(vR)), sd_BLANK=HC.ci(np.sqrt(vB)), sd_TODAY=HC.ci(np.sqrt(vT)), excess_REAL=HC.ci(HC.ssq(vR - vB)), excess_TODAY=HC.ci(HC.ssq(vT - vB)), delta=HC.ci(vR - vT), s=HC.ci(HC.ssq(vR - vT)), mean_REAL=HC.ci(S['R'][0] - S['B'][0]), mean_TODAY=HC.ci(S['T'][0] - S['B'][0]))
                o['word'] = word(o['delta'], o['excess_REAL'][0], o['s'][2]) + ('' if (nm == 'all' and lab.startswith('ONE')) else '  (report-only)'); C[f'{nm} | {lab}'] = o
                P(f'  {nm:5s} {lab}: n {o["n"]} on {o["places"]} places | sd REAL {o["sd_REAL"][0]:.3f}, TODAY {o["sd_TODAY"][0]:.3f}, BLANK {o["sd_BLANK"][0]:.3f} | spread beyond BLANK: REAL {g(o["excess_REAL"])}, TODAY {g(o["excess_TODAY"])} | Delta (var REAL - var TODAY) {g(o["delta"])}, s {g(o["s"])} | mean beyond BLANK: REAL {g(o["mean_REAL"])}, TODAY {g(o["mean_TODAY"])} | WORD {o["word"]}')
    json.dump(J, open(a.out, 'w'), indent=1); open(a.out[:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest='cmd', required=True); m = sp.add_parser('measure'); [m.add_argument(x) for x in ('pack', 'split', 'ink', 'npz', 'out')]
    n = sp.add_parser('analyse'); n.add_argument('out'); n.add_argument('pairs', nargs='+'); a = p.parse_args(); measure(a) if a.cmd == 'measure' else analyse(a)
