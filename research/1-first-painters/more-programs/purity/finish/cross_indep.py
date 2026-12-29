"""lab finish INDEPENDENT CHECK driver (report-only). Runs code/indep59.py (independent, NOT blind: no the painter lab code imported or copied; 3 conventions not in the test rules equal the painter lab's, see its docstring) beside three others:
- finish_score.py's lines: rule59 ADD and ADDC. Its ADDC block is also away3d's step-1 way: rule59 bound + away3d's power;
- the painter lab's FILED step-2 scorer proof3d.py fddc56d9, run read-only (its est = ADDC with a bootstrap place part);
- the fixture set:
  - the 10 made-up cases of code/cross_proof3d.py (P = R, the .8 edge, P = half R, P = 0 with strong R, yardstick blind; two made-up structures);
  - the away3d-format test (dry/away_synth);
  - D2 = the painter lab's gate4 readers on 12 TRAINING-HALF 1B letters (seen; dummy for this purpose);
  - D1 = random readers with unpaired seeds, through proof3d (both scorers must refuse);
  - the cue-only case: P = R with a cue-only gain over half the gain. finish's word against proof3d's.
No LIST_ea1 / V2 / cross-half / held-out file is opened; PAIRS_P2 and SPOTS33 are not opened. the painter lab's files are only read; outputs go to OUTDIR.
"""
import contextlib, glob, hashlib, io, json, os, subprocess, sys
import numpy as np
F = 'LABS/LAB_PURITY_0211/finish'; NX = 'LABS/first_painters/code/proxy4/next'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
assert md5f(f'{NX}/proof3d.py') == 'fddc56d974d5c896005980e5b3b3e774', 'proof3d.py is not the filed fddc56d9'
sys.path.insert(0, f'{F}/code'); import indep59 as I
sys.path.insert(0, NX); import proof3d as P3
out = sys.argv[1]; os.makedirs(out, exist_ok=True); ME = md5f(f'{NX}/proof3d.py'); PY = sys.executable
L_ = []; say = lambda s='': (print(s), L_.append(s)); rows = []
def w91(T, R, pw):
    if R[1] <= .05: return 'YARDSTICK TOO WEAK'
    if T[1] > 0: return 'PARITY LINE MET'
    if T[2] < 0: return 'CLEARLY BELOW'
    return "CAN'T TELL AT THIS SIZE" if pw < .5 else 'PARITY LINE NOT MET'
def short(w):
    w = w.upper(); return next((k for k in ('YARDSTICK TOO WEAK', 'PARITY LINE MET', 'CLEARLY BELOW', "CAN'T TELL AT THIS SIZE", 'PARITY LINE NOT MET') if w.startswith(k)), w)
def to_proof(Z, d, arm, grp):
    """a FINISH_IN group -> proof3d's PROOF__*.npz + SEAL.json (tgtink = paste, tgtfill = seam; the report-only versions own / target / ownfill get made-up values)"""
    os.makedirs(d, exist_ok=True); g = np.random.default_rng(77); W = {}; keys = [str(k) for k in Z[f'{grp}_key']]; Lt = len(Z['letter'])
    for r, k in enumerate(keys):
        c, s = k.split(':'); s = s.lstrip('s'); n = f'T3__{arm}__{c}__s{s}'; W[n] = n; X = np.zeros((len(P3.VER), Lt))
        X[P3.VER.index('tgtink')] = Z[f'{grp}_paste'][r]; X[P3.VER.index('tgtfill')] = Z[f'{grp}_seam'][r]
        for v in ('own', 'target', 'ownfill'): X[P3.VER.index(v)] = np.clip(Z[f'{grp}_seam'][r] + g.normal(0, .02, Lt), 0, 1)
        np.savez(f'{d}/PROOF__{n}.npz', X=X, letter=np.arange(Lt), b=np.asarray(Z['cls']).astype(int), comp=np.asarray(Z['place']).astype(str), set=np.array(['SEL'] * Lt), same=np.ones(Lt, bool),
                 meta=json.dumps(dict(run=n, weights=n, pairs='x', scorer=ME, dry=True)))
    json.dump(dict(arm=arm, weights=W, dry=True, split=''), open(f'{d}/SEAL.json', 'w'))
def run_proof3d(Z, tag):
    fr, fp, res = f'{out}/{tag}_RP', f'{out}/{tag}_XS', f'{out}/{tag}_RESULT.json'; to_proof(Z, fr, 'RP', 'R'); to_proof(Z, fp, 'XS', 'P'); os.path.exists(res) and os.remove(res); f = io.StringIO()
    try:
        with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f): P3.proof(fr, f'{fr}/SEAL.json', fp, f'{fp}/SEAL.json', res)
    except BaseException as e: open(f'{out}/{tag}_proof3d.txt', 'w').write(f.getvalue()); return None, f'{type(e).__name__}: {e}'
    open(f'{out}/{tag}_proof3d.txt', 'w').write(f.getvalue()); return json.load(open(res)), None
def restrict(Z, oj=None):
    """the letters finish_score's PHerc0814 block scores: scroll PHerc0814, scored by >= 1 P and >= 1 R reader; checked against finish's filed id-list md5 when its output is given"""
    Z = {k: np.asarray(v) for k, v in dict(Z).items()}; L = len(Z['letter']); f = lambda a: np.asarray(Z[a + '_paste'], float) - np.asarray(Z[a + '_seam'], float)
    m = (Z['scroll'].astype(str) == 'PHerc0814') & (~np.isnan(f('P'))).any(0) & (~np.isnan(f('R'))).any(0)
    if oj: h = hashlib.md5('\n'.join(sorted(Z['letter'][m].astype(str))).encode()).hexdigest(); assert h == json.load(open(oj))['decisive_letters_md5'], f'{oj}: letter set NOT aligned with finish'
    return {k: (v[:, m] if v.ndim == 2 and v.shape[1] == L else v[m] if k in ('letter', 'place', 'cls', 'scroll', 'source') else v) for k, v in Z.items()}
def finish_block(o):
    Q = json.load(open(o)); O = Q['blocks']['PHerc0814']['places']; return Q, O
def compare(tag, label, Z, o_finish, J):
    O = I.lines(Z); Q, Fo = finish_block(o_finish); A = Fo.get('addc'); assert A, f'{tag}: rule59 did not apply in finish'
    nm = dict(R='R', P='P', T='P_minus_08R', D='P_minus_R'); d_add = max(abs(a - b) for k in nm for a, b in zip(O[k]['ADD'], A['ADD'][nm[k]]))
    d_addc = max(abs(a - b) for k in nm for a, b in zip(O[k]['ADDC'], A['ADDC'][nm[k]])); d_me = abs(O['R']['me'] - A['places'])
    pw = O['power']; d_pw = max(abs(pw['ADDC'][0] - A['ADDC']['power']['same_places']), abs(pw['ADDC'][1] - A['ADDC']['power']['unrelated_places']),
                                abs(pw['ADD'][0] - A['ADD']['power']['same_places']), abs(pw['ADD'][1] - A['ADD']['power']['unrelated_places']))
    wi = w91(O['T']['ADDC'], O['R']['ADDC'], min(pw['ADDC'])); row = dict(tag=tag, label=label, indep_vs_finish_ADD=d_add, indep_vs_finish_ADDC=d_addc, me_diff=d_me, power_diff=d_pw, word91_indep=wi, finish_word85=Q['word'])
    s = f"  {label:34s} indep vs finish: ADD max |diff| {d_add:.1e}, ADDC {d_addc:.1e}, power {d_pw:.1e}, eff places {d_me:.1e}"
    if J is not None:
        jm = dict(R=J['R'], P=J['P'], T=J['parity']['pooled'], D=J['diff']); d_pt = max(abs(O[k]['value'] - jm[k][0]) for k in nm)
        hw = {k: (O[k]['ADDC'][2] - O[k]['ADDC'][1]) / 2 / jm[k][1] - 1 for k in nm}; d_pw3 = max(abs(a - b) for a, b in zip(pw['ADDC'], J['power'])); agree = short(J['word']) == wi
        row |= dict(proof3d_points=d_pt, proof3d_halfwidth_rel=hw, proof3d_power=d_pw3, proof3d_word=J['word'], word_agree=agree)
        s += f" | vs proof3d: points {d_pt:.1e}, half-widths {min(hw.values()):+.3f}..{max(hw.values()):+.3f}, power {d_pw3:.3f}; (91) word indep '{wi}' / proof3d '{short(J['word'])}' -> {'AGREE' if agree else 'DIFFER'}"
    else: s += f"; (91) word from indep: '{wi}'"
    say(s); rows.append(row)
say(f'lab finish INDEPENDENT CHECK: indep59.py {md5f(F + "/code/indep59.py")} (independent, NOT blind: no the painter lab code imported or copied; 3 conventions not in the fileds equal the painter lab\'s; closed-form place part, anti-conservative at few places) beside finish_score.py {md5f(F + "/code/finish_score.py")} (rule59 ADD / ADDC; its ADDC = away3d\'s step-1 way) and proof3d.py fddc56d9 (the painter lab, filed step-2 scorer, read-only)')
say('Letters: every line below uses the same letters in all three scorers: the PHerc0814 letters finish_score decides on, matched to its filed id-list md5 (0139 letters are a side line, not compared).'); say(); say('A. made-up fixtures (code/cross_proof3d.py; every cell reads every letter; 3 cells x 4 seeds)')
for f in sorted(glob.glob(f'{F}/dry/cross_proof3d/d*_FINISH_IN.npz')):
    t = os.path.basename(f)[:5]; Zm = np.load(f); lab = {'c0': 'P = R', 'c1': 'P = .8 R (edge)', 'c2': 'P = half of R', 'c3': 'P = 0, strong R', 'c4': 'yardstick blind'}[t[3:5]] + (' | 8 places' if t[1] == '0' else ' | 23 places')
    compare(t, lab, restrict(Zm, f'{F}/dry/cross_proof3d/{t}_OUT.json'), f'{F}/dry/cross_proof3d/{t}_OUT.json', json.load(open(f'{F}/dry/cross_proof3d/{t}_RESULT.json')))
say(); say("B. away3d-format test and D2 (the painter lab's gate4 readers on 12 TRAINING-HALF 1B letters), proof3d run read-only on converted copies")
for t, fin, o, lab in (('away', f'{F}/dry/away_synth/FINISH_IN.npz', f'{F}/dry/away_synth/OUT_DECLARE.json', 'away3d-format P = R (1 cell x 3 seeds)'), ('D2', f'{F}/dry/D2_GATE4.npz', f'{F}/dry/OUT_D2_GATE4.json', 'D2 gate4 S vs R (1 cell x 2 seeds)')):
    Zb = restrict(np.load(fin, allow_pickle=False), o); J, err = run_proof3d(Zb, t)
    if err: say(f'  {lab}: proof3d stopped: {err}')
    compare(t, lab, Zb, o, J)
say(); say('C. D1 (random readers, P seeds 901-903, R seeds 1-3: not paired) through proof3d')
J, err = run_proof3d(restrict(np.load(f'{F}/dry/D1_RANDOM.npz', allow_pickle=False)), 'D1'); say(f"  proof3d: {'REFUSED: ' + err if err else 'ran (UNEXPECTED)'}; finish_score: a real run of this design is refused (rule59 does not apply), dry shows the flagged fallback")
rows.append(dict(tag='D1', proof3d_refused=bool(err), proof3d_message=err))
say(); say("D. the cue-only case: made-up P = R (8 places), DECLARE cue gain .10, cue-only gain .06 (over half)")
d = json.load(open(f'{F}/dry/away_synth/DECLARE.json')); d['cue'] = dict(d['cue'], gain=.10, cue_gain=.06, name='made-up cue-only line over half the gain'); json.dump(d, open(f'{out}/DECLARE_CUE.json', 'w'), indent=1)
r_ = subprocess.run(['nice', '-n', '17', 'taskpolicy', '-b', PY, '-I', '-B', f'{F}/code/finish_score.py', f'{F}/dry/cross_proof3d/d0_c0_FINISH_IN.npz', f'{out}/DECLARE_CUE.json', f'{out}/OUT_CUE', '--dry'], capture_output=True, text=True)
assert r_.returncode == 0, r_.stderr[-500:]; wq = json.load(open(f'{out}/OUT_CUE.json'))['word']; wp = json.load(open(f'{F}/dry/cross_proof3d/d0_c0_RESULT.json'))['word']
say(f"  finish_score: '{wq}' ({json.load(open(f'{out}/OUT_CUE.json'))['why'].split(' [')[0].strip()}) | proof3d: '{wp}'")
say("  DIFFERENCE, by design: proof3d's word covers item 1 only and says '(85) 1.3 and 1.4 still decide' (the cue-only line is the painter lab's cue3d.py, read separately); finish_score folds items 3-4 into its (85) word.")
rows.append(dict(tag='cue', finish_word=wq, proof3d_word=wp))
r1 = [r for r in rows if 'indep_vs_finish_ADDC' in r]; r3 = [r for r in r1 if 'proof3d_points' in r]
say(); say(f"SUMMARY: indep59 (independent, not blind) vs finish_score: ADD max |diff| {max(r['indep_vs_finish_ADD'] for r in r1):.1e}, ADDC {max(r['indep_vs_finish_ADDC'] for r in r1):.1e}, power {max(r['power_diff'] for r in r1):.1e} over {len(r1)} fixtures; "
    f"vs proof3d: points {max(r['proof3d_points'] for r in r3):.1e}, half-widths within {100 * max(abs(v) for r in r3 for v in r['proof3d_halfwidth_rel'].values()):.1f} %, power within {max(r['proof3d_power'] for r in r3):.3f}, (91) words agree {sum(r['word_agree'] for r in r3)} / {len(r3)}; "
    f"D1 refused by proof3d: {rows[-2]['proof3d_refused']}; cue case: named difference (by design)")
open(f'{out}/INDEP_CHECK.txt', 'w').write('\n'.join(L_) + '\n'); json.dump(rows, open(f'{out}/INDEP_CHECK.json', 'w'), indent=1, default=float)
