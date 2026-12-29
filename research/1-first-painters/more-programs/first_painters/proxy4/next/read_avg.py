"""
reading of real faint letters? The HS reader pools 3 times (output grid 8 px), so one pass sees each letter at one grid phase; (141) / FIX2X2 showed the phase jitter is about a faint letter's size.
SAME BENCH: read_mix.py cd485b4b UNCHANGED for letters, NEAR, D, b, ranking against the window's own bare px, statistics (est) and words; the MR reading's seal MR_SEAL ad364454 (12 weights: MB, MX,
  MR x seeds 511-514; no new weight); the same letters and places (TINY_SHARES, kit SPLIT3 9a50c243, the cgen5 pack, (105) test rules R114).
THREE MAPS per weight and window, each then px.smooth'ed and ranked exactly as read_mix.score:
  SINGLE: px.infer on the window as is (= read_mix's map; INTEGRITY: every SINGLE score must equal MRREAD_scores dc8e19b9 exactly, all 12 weights, else STOP before any line).
  AVG4 (the test): the mean of the maps on grid offsets (0,0), (0,4), (4,0), (4,4) ((141)'s sub-stride set).
  AVG8 (the control): the mean on (0,0), (0,8), (8,0), (8,8): offsets that are whole strides, so the SAME grid phase; it carries every side effect of the shifting (edge padding, re-tiling,
    averaging four passes) but no new phase. If averaging lifts only because of side effects, AVG8 lifts too.
  A shift (oy, ox): the window moved up-left by (oy, ox) px, its far edge filled by reflection (np.pad 'reflect'), px.infer, then moved back; the first oy rows / ox columns, which the shifted
    pass never sees, are averaged over the passes that do ((0,0) always does). Scoring uses the window interior; the 64 px tiling margin of px.infer is unchanged.
LINES, as the test rulesd fixes them (est = read_mix.est: places resampled, sqrt-n weights, 4000 draws, seeds as rows; at 99 % its ends are .5 / 99.5 instead of 2.5 / 97.5):
  CONTROLS (unchanged from the MR reading, SINGLE, 95 %): (a) MB alone INTACT (ii) > 0; (b) MX - MB with letter and NEAR swapped by a coin includes 0.
  THE DECIDER: MB AVG4 - MB SINGLE, paired by letter, (ii) all faint letters, 99 %:
    AVERAGING LIFTS FAINT READING if the lower end > 0; NO LIFT SHOWN if the interval includes 0 and its upper end < +.010; else OPEN. Words only if CONTROLS PASS.
  BARE PLACEBO ((131)'s): for each letter with >= 2 NEAR sites, NEAR 1 (filed order) stands in for the letter and its NEAR is the mean of the other NEAR sites; scored both ways (SINGLE and
    AVG4) with the same ranks; MB placebo AVG4 - SINGLE (ii), 99 %: if its lower end > 0, every word is tagged AVERAGING RAISES BARE TOO (the judge rules on the reading).
  Beside, never deciders (MRREAD's decisions stand): the same AVG4 - SINGLE and placebo lines for MX and MR; (i) non-bright and 0814 apart for MB; each arm alone under SINGLE / AVG4 / AVG8;
    MX - MB, MR - MB, MR - MX under SINGLE and under AVG4 with their half-widths; AVG8 (the painter lab's addition, no word): offsets of whole strides, same grid phase, so it shows what shifting and
    averaging do without a new phase (MB AVG8 - SINGLE and MB AVG4 - AVG8 printed).
LIMITS: tuning ground (fold 0's faint letters of 0139 / 0500P2; 0814 apart); a scoring-method test, not a 0211 claim; compute x7 (about 40 min on the Mac GPU, alone via gpuq).
  read_avg  PACK SPLIT3 SHARES ROOTS MR_SEAL MR_SCORES OUT --test rules F --test rules-md5 M --device D [--go F]"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, read_mix as R
R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb' or R.stop('read_mix.py is not the checked cd485b4b')
MRSEAL, MRSC = 'ad364454215175d9d1b622f1299731ac', 'dc8e19b98b158c31fcf30ba37d4c3d6c'; ARMS = ('MB', 'MX', 'MR')
OFFS = dict(SINGLE=((0, 0),), AVG4=((0, 0), (0, 4), (4, 0), (4, 4)), AVG8=((0, 0), (0, 8), (8, 0), (8, 8)))
def shifted(px, m, x, st, dev, oy, ox):
    """the map at original coordinates of the window moved by (oy, ox); NaN where the shifted pass has no view"""
    if oy == ox == 0: return px.infer(m, x, st, dev)
    H_, W_ = x.shape[1:]; xs = np.pad(x[:, oy:, ox:], ((0, 0), (0, oy), (0, ox)), mode='reflect'); o2 = px.infer(m, xs, st, dev); o = np.full((H_, W_), np.nan, np.float32); o[oy:, ox:] = o2[:H_ - oy, :W_ - ox]; return o
def score3(a, P, L, Z):
    """{kind: {name: [(letter, mean NEAR, [NEAR])]}}, read_mix.score's ranking on each kind's map"""
    import torch; torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = R.A.frozen(); R.T3.stem3.add(px, a2); R.T3.stem3.full_precision(); S = {k: {} for k in OFFS}; ws = sorted({e['w'] for e in L})
    for n, h in Z['weights'].items():
        r = R.find(a.roots, n); R.md5(f'{r}/{n}.pt') == h or R.stop(f'{n} is not the sealed weight'); m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{r}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); t0 = time.time()
        for k in OFFS: S[k][n] = [None] * len(L)
        for w in ws:
            nm = P.names[w]; st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda x: P.sv[w]), P=staticmethod(lambda x: P.pap[w]))), [nm], {})[0]; x = np.asarray(P.sv[w]); mp = {}
            for k, oo in OFFS.items():
                for o in oo:
                    if o not in mp: mp[o] = shifted(px, m, x, st, a.device, *o)
                raw = mp[(0, 0)] if k == 'SINGLE' else np.nanmean(np.stack([mp[o] for o in oo]), 0); sm = px.smooth(raw); sb = np.sort(sm[px.allow_of(P.t[w], P.pap[w])])
                rk = lambda e, p: float(px.rank_in(sb, sm[p[0]:p[0] + e['k'].shape[0], p[1]:p[1] + e['k'].shape[1]][e['k']]).mean())
                for i, e in enumerate(L):
                    if e['w'] == w: z = [rk(e, p) for p in e['near']]; S[k][n][i] = (rk(e, e['own']), float(np.mean(z)), z)
        print(f'read {n}: {len(ws)} windows x {len({o for oo in OFFS.values() for o in oo})} passes, {time.time() - t0:.0f} s', flush=True)
    return S
import inspect; _src = inspect.getsource(R.est); _src.count('[2.5, 97.5]') == 1 or R.stop('read_mix.est differs'); _g = dict(R.__dict__); exec(_src.replace('def est(', 'def est99(').replace('[2.5, 97.5]', '[.5, 99.5]'), _g); est99 = _g['est99']
def lines(L, S):
    pl, sc, b = np.array([e['place'] for e in L]), np.array([e['scroll'] for e in L]), np.array([e['b'] for e in L]); dec = np.isin(sc, R.DEC); app = sc == R.APART; out, J = [], dict(lines={})
    nm = lambda x, s: f'T3__{x}__{R.CELL}__s{s}'; coin = np.random.default_rng(6464).random(len(L)) < .5
    G = lambda k, x, f: np.array([[f(S[k][nm(x, s)][i], i) for i in range(len(L))] for s in R.SEEDS])
    intact = lambda q, i: q[0] - q[1]; shuf = lambda q, i: (q[1] - q[0]) if coin[i] else (q[0] - q[1]); plac = lambda q, i: (q[2][0] - float(np.mean(q[2][1:]))) if len(q[2]) >= 2 else np.nan
    V = {k: {x: dict(intact=G(k, x, intact), shuf=G(k, x, shuf), plac=G(k, x, plac)) for x in ARMS} for k in OFFS}
    def line(tag, val, sel, word=None, e=R.est):
        kk = sel & np.isfinite(val).all(0); v, lo, hi, np_ = e(val[:, kk], pl[kk]); w = word(lo, hi) if word else ''; J['lines'][tag] = dict(value=v, lo=lo, hi=hi, places=np_, letters=int(kk.sum()), word=w)
        out.append(f'{tag}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] half-width {(hi - lo) / 2:.4f}, {int(kk.sum())} letters on {np_} places' + (f'  -> {w}' if w else '')); return v, lo, hi
    ca = line('CONTROL (a) MB alone SINGLE INTACT (ii)', V['SINGLE']['MB']['intact'], dec); cb = line('CONTROL (b) MX - MB SINGLE, letter and NEAR swapped by a coin', V['SINGLE']['MX']['shuf'] - V['SINGLE']['MB']['shuf'], dec)
    ok = ca[0] > 0 and cb[1] <= 0 <= cb[2]; out.append('CONTROLS ' + ('PASS' if ok else 'FAIL: NO WORD')); J['controls_pass'] = ok
    pb = line('PLACEBO MB AVG4 - SINGLE (NEAR 1 against NEAR 2-3), (ii), 99 %', V['AVG4']['MB']['plac'] - V['SINGLE']['MB']['plac'], dec, e=est99); bare = pb[1] > 0; J['bare_rises'] = bare
    line('placebo MB SINGLE alone (ii), 99 %', V['SINGLE']['MB']['plac'], dec, e=est99); line('placebo MB AVG4 alone (ii), 99 %', V['AVG4']['MB']['plac'], dec, e=est99)
    tag = '  [AVERAGING RAISES BARE TOO]' if bare else ''
    wd = (lambda lo, hi: ('AVERAGING LIFTS FAINT READING' if lo > 0 else 'NO LIFT SHOWN' if lo <= 0 <= hi and hi < .010 else 'OPEN') + tag) if ok else None
    D = 'DECIDER MB AVG4 - MB SINGLE, paired by letter, (ii) all faint letters, 99 %'; line(D, V['AVG4']['MB']['intact'] - V['SINGLE']['MB']['intact'], dec, wd, est99); J['decider'] = J['lines'][D]
    out.append('BESIDE, NO WORD (never deciders; MRREAD stands):')
    line('MB AVG4 - SINGLE (i) non-bright, 99 %', V['AVG4']['MB']['intact'] - V['SINGLE']['MB']['intact'], dec & (b <= 0), e=est99); line('MB AVG4 - SINGLE 0814 apart, 99 %', V['AVG4']['MB']['intact'] - V['SINGLE']['MB']['intact'], app, e=est99)
    line('MB AVG8 - SINGLE (ii), 99 % (whole-stride shifts: no new phase)', V['AVG8']['MB']['intact'] - V['SINGLE']['MB']['intact'], dec, e=est99); line('MB AVG4 - AVG8 (ii), 99 % (the phase part)', V['AVG4']['MB']['intact'] - V['AVG8']['MB']['intact'], dec, e=est99)
    for x in ('MX', 'MR'):
        line(f'{x} AVG4 - SINGLE (ii), 99 %', V['AVG4'][x]['intact'] - V['SINGLE'][x]['intact'], dec, e=est99); line(f'{x} placebo AVG4 - SINGLE (ii), 99 %', V['AVG4'][x]['plac'] - V['SINGLE'][x]['plac'], dec, e=est99)
    for x in ARMS:
        for k in OFFS: line(f'{x} alone {k} INTACT (ii)', V[k][x]['intact'], dec)
    for x, r in (('MX', 'MB'), ('MR', 'MB'), ('MR', 'MX')):
        for k in ('SINGLE', 'AVG4'): line(f'{x} - {r} under {k} (ii)', V[k][x]['intact'] - V[k][r]['intact'], dec)
    return J, out
def main(a):
    (os.path.exists(a.out + '.json') or os.path.exists(a.out + '_scores.npz')) and R.stop('read once already'); a.device != 'mps' or a.go and os.path.exists(a.go) or R.stop('no gpuq grant')
    a.filed_md5 == R.R114 and R.md5(a.filed) == a.filed_md5 and "fold 0's faint letters" in open(a.filed).read() or R.stop('(105): no test rules that names these letters')
    R.md5(a.seal) == MRSEAL or R.stop('not the MR reading seal'); R.md5(a.mrsc) == MRSC or R.stop('not the MR reading scores'); Z = json.load(open(a.seal)); R.md5(a.split) == Z['split'] or R.stop('other split')
    P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters:', C, flush=True); F = json.loads(str(np.load(a.mrsc)['S'])); S = score3(a, P, L, Z)
    dd = max(abs(x - y) for n in F for p, q in zip(F[n], S['SINGLE'][n]) for x, y in zip([p[0], p[1]] + p[2], [q[0], q[1]] + q[2])); print(f'LARGEST SINGLE DIFFERENCE FROM THE MR READING ({len(F)} weights): {dd:.3g}', flush=True)
    (dd == 0 and len(F) == 12 and set(F) == set(S['SINGLE'])) or R.stop('SINGLE differs from the MR reading')
    np.savez(a.out + '_scores.npz', S=json.dumps(S), seal=MRSEAL, code=R.md5(os.path.abspath(__file__)), first_diff=dd); J, out = lines(L, S); print('\n'.join(out))
    J |= dict(letters=C, seal=MRSEAL, mr_scores=MRSC, code=R.md5(os.path.abspath(__file__)), read_mix=R.md5(R.__file__), filed=a.filed_md5, single_diff=dd, offs={k: list(v) for k, v in OFFS.items()}); json.dump(J, open(a.out + '.json', 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'mrsc', 'out')]; p.add_argument('--test rules', required=True); p.add_argument('--test rules-md5', required=True); p.add_argument('--device', default='mps', choices=['cpu', 'mps']); p.add_argument('--go'); main(p.parse_args())
