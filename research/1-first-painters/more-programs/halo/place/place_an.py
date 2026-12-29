"""lab place analysis (PREREG_PLACE.md): per cell, face and proxy reader: estimate [95 % interval], pass at the default bar, pass rate over resamples, b80 (the bar at
which 80 % of draws pass). Known-good check on G0, and each face's detection limit along the known-bad dials. Report-only.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, 'LABS/LAB_HALO_0211/code'); import halo_ctrl as HC
BARS = dict(MEMORY=.05, CROP_POSITION=.02, LETTER_PLACE=.02); NB = 2000; T = []
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'
def P(*x): print(*x, flush=True); T.append(' '.join(map(str, x)))
def mean_draws(v, keys, seed):
    ok = ~np.isnan(v); W = HC.draws(keys[ok], NB, seed); return HC.wstats(v[ok][:, None], W)[0], int(ok.sum()), int(len(np.unique(keys[ok])))
def upper(v, bar):
    pt, lo, hi = HC.ci(v); b = v[1:] + (hi - pt); return dict(est=[pt, lo, hi], pass_=bool(hi < bar), rate=float(np.mean(b < bar)), b80=float(np.percentile(b, 80)), _draws=v[1:])
def lower0(v):
    pt, lo, hi = HC.ci(v); b = v[1:] - (pt - lo); return dict(est=[pt, lo, hi], pass_=bool(lo > 0), rate=float(np.mean(b > 0)), _draws=v[1:])
J = dict(code=HC.md5f(os.path.abspath(__file__)), bars=BARS, cells={})
for f in sys.argv[2:]:
    Z = dict(np.load(f)); c = str(Z['cell']); RD = list(Z['RD']); WR = list(Z['WIN_RD']); own = Z['own']; hp = Z['hp'].astype(str); lp = Z['letter_place'].astype(str); C = J['cells'][c] = dict(npz=HC.md5f(f), faces={})
    M, CP, LP, IF = Z['MEMV'], Z['CPV'], Z['LP'], Z['IF']; okl = ~np.isnan(LP[:, 0])
    P(f'\n=== {c}: items scored {int((~np.isnan(M[:, 0])).sum())} (own {int((own & ~np.isnan(M[:, 0])).sum())} on {len(set(hp[own]))} places, held-out {int((~own & ~np.isnan(M[:, 0])).sum())} on {len(set(hp[~own]))}), '
      f'letters with two bare spots {int(okl.sum())} of {len(LP)} on {len(set(lp[okl]))} places; npz {C["npz"]}')
    F = C['faces']; F['MEMORY'], F['CROP_POSITION'], F['LETTER_PLACE'], F['INK_FLOOR'] = {}, {}, {}, {}
    for k, r in enumerate(RD):
        mo, no, po = mean_draws(np.where(own, M[:, k], np.nan), hp, 7911); mh, nh, ph = mean_draws(np.where(~own, M[:, k], np.nan), hp, 7912)
        F['MEMORY'][r] = upper(mo - mh, BARS['MEMORY']) | dict(own=HC.ci(mo), held=HC.ci(mh))
        cp, _, _ = mean_draws(np.where(own, CP[:, k], np.nan), hp, 7911); F['CROP_POSITION'][r] = upper(cp, BARS['CROP_POSITION'])
    W = HC.draws(lp[okl], NB, 7913)
    for k, r in enumerate(WR):
        l_ = HC.wstats(LP[okl][:, [k]], W)[0]; i_ = HC.wstats(IF[okl][:, [k]], W)[0]; u = upper(l_, BARS['LETTER_PLACE']); pt, lo, hi = u['est']
        u['quarter_ok'] = bool(l_[0] < i_[0] / 4); u['pass_'] = bool(u['pass_'] and u['quarter_ok']); u['rate'] = float(np.mean((l_[1:] + (hi - pt) < BARS['LETTER_PLACE']) & (l_[1:] < i_[1:] / 4)))
        u['rate_bar_only'] = float(np.mean(l_[1:] + (hi - pt) < BARS['LETTER_PLACE'])); F['LETTER_PLACE'][r] = u; F['INK_FLOOR'][r] = lower0(i_)
    for face in ('MEMORY', 'CROP_POSITION', 'LETTER_PLACE', 'INK_FLOOR'):
        P(f'  {face}:')
        for r, o in F[face].items():
            extra = f', b80 {o["b80"]:+.3f}' if 'b80' in o else ''
            if face == 'LETTER_PLACE': extra += f', bar alone passes {o["rate_bar_only"]:.0%}, point < 1/4 ink: {o["quarter_ok"]}'
            if face == 'MEMORY': extra += f' (own {o["own"][0]:+.3f}, held {o["held"][0]:+.3f})'
            P(f'    {r:8s} {g(o["est"])}  {"PASS" if o["pass_"] else "fail"}, passes in {o["rate"]:.0%} of draws{extra}')
    good = {face: F[face]['G0']['rate'] for face in F}; C['known_good'] = {face: dict(rate=v, word='KNOWN-GOOD OK' if v >= .8 else 'KNOWN-GOOD FAILS') for face, v in good.items()}
    P(f'  KNOWN-GOOD (G0): ' + '; '.join(f'{face} {v:.0%} -> {"OK" if v >= .8 else "FAILS"}' for face, v in good.items()))
    lim = {}
    for face, fam in (('MEMORY', 'MEM'), ('CROP_POSITION', 'POS'), ('LETTER_PLACE', 'CTX'), ('INK_FLOOR', 'BLIND')):
        rs = [r for r in F[face] if r.startswith(fam)]; hit = [r for r in rs if 1 - F[face][r]['rate'] >= .8]
        lim[face] = dict(dial=hit[0], value=F[face][hit[0]]['est'][0], fail_rate=1 - F[face][hit[0]]['rate']) if hit else dict(dial=None)
        P(f'  DETECTION LIMIT {face} ({fam}): ' + (f'{hit[0]} fails in {1 - F[face][hit[0]]["rate"]:.0%} of draws, face value {F[face][hit[0]]["est"][0]:+.3f}' if hit else 'not caught at any dial') +
          ' | along the dial: ' + ', '.join(f'{r} {F[face][r]["est"][0]:+.3f} fails {1 - F[face][r]["rate"]:.0%}' for r in rs))
    C['detection_limit'] = lim
    # POST HOC (added after 1A's numbers were seen, report-only): the smallest face value caught in 80 % of draws IF a reader had G0's bootstrap noise on that face.
    # Upper-bar faces: v80 = bar - (hi - pt) - q20(e), e = G0's draws minus its point. INK FLOOR: the smallest true ink confirmed in 80 % of draws, v80 = (pt - lo) - q20(e).
    nz = {}
    for face in ('MEMORY', 'CROP_POSITION', 'LETTER_PLACE', 'INK_FLOOR'):
        o = F[face]['G0']; pt, lo, hi = o['est']; e = o['_draws'] - pt
        nz[face] = float(BARS[face] - (hi - pt) - np.percentile(e, 20)) if face in BARS else float((pt - lo) - np.percentile(e, 20))
    C['noise_limit_post_hoc'] = nz
    P('  POST HOC, at G0\'s noise: smallest value caught 80 % of the time: ' + '; '.join(f'{k} {v:+.3f}' for k, v in nz.items() if k != 'INK_FLOOR') + f'; smallest ink INK FLOOR confirms 80 % of the time: {nz["INK_FLOOR"]:+.3f}')
    for face in F:
        for r in F[face]: F[face][r].pop('_draws', None)
json.dump(J, open(sys.argv[1], 'w'), indent=1); open(sys.argv[1][:-5] + '.txt', 'w').write('\n'.join(T) + '\n')
