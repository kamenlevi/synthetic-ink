"""lab finish: compose FINISH_RESULT.txt / .json from the dry outputs, the metas, NARRATIVE.json and md5s. Report-only."""
import glob, hashlib, json, os
import numpy as np
F = 'LABS/LAB_PURITY_0211/finish'
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
f3 = lambda r: f'{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]'
N = json.load(open(f'{F}/NARRATIVE.json')); L, J = [], dict(narrative=N)
say = L.append
say(f"lab finish RESULT, {N['stamp']}. Report-only, dry test only (training halves, dummy readers); no held-out letter touched. finish_score.py {md5f(F + '/code/finish_score.py')}")
say(''); say('ANSWER'); [say('  ' + x) for x in N['answer']]
say(''); say('WHAT WAS BUILT'); code = {n: md5f(f'{F}/code/{n}') for n in ('finish_score.py', 'away_to_finish.py', 'finish_crops2d.py', 'finish_synth.py', 'away_synth_build.py', 'cross_rule59.py', 'cross_coverage.py', 'make_refusal_inputs.py', 'cross_proof3d.py', 'run_all_checks.sh', 'make_inputs.py', 'make_result.py')}
[say(f'  code/{n} {h}') for n, h in code.items()]; J['code'] = code
say(''); say('SELF-CHECKS'); [say('  ' + x) for x in N['selfchecks']]
say(''); say('DRY TEST 1: SYNTHETIC CASES (each cell scores only its own letters, so rule59 does not apply: the dry redraw fallback decides here, flagged; a REAL run on this design is refused) on the real structure of 76 PHerc0814 training-half letters, 26 places (1A + 1B, lab place spots); weighting places; power from R alone')
say(f"  {'case':16s} {'R (INK AWAY FROM PLACE)':26s} {'P - .8R':26s} {'power same | unrelated':24s} word (expected)")
syn = {}
for f in sorted(glob.glob(f'{F}/dry/synth/OUT_*.json')):
    k = os.path.basename(f)[4:-5]; Q = json.load(open(f)); O = Q['blocks']['PHerc0814'][Q['weighting']]; syn[k] = dict(word=Q['word'], why=Q['why'], R=O['R'], T=O['P_minus_08R'], P=O['P'], power=O['power'], seconds=Q['seconds'])
    say(f"  {k:16s} {f3(O['R']):26s} {f3(O['P_minus_08R']):26s} {100 * O['power']['same_places']:3.0f} % | {100 * O['power']['unrelated_places']:3.0f} %{'':10s} '{Q['word']}'{Q['why']}  ({N['expected'].get(k, '?')})")
J['synthetic'] = syn
say(''); say("DRY TEST 2: CROSS-CHECK WITH the painter lab'S WAY on one shared input (code/cross_rule59.py; every reader scores every letter, paired; places weighting)")
[say('  ' + x.rstrip()[:300]) for x in open(f'{F}/dry/CROSS_RULE59.txt') if x.strip()]
for k, nm in (('tiny_rand', 'DRY TEST 3a: TINY REAL-NET RUN, random-weight HS readers (1 + 1), 2 letters'), ('tiny_g4', "DRY TEST 3b: TINY REAL-NET RUN, the painter lab's gate4 S (paint) vs R (real ink) s81, 2 SEEN letters"), ('D1_RANDOM', 'DRY TEST 4: RANDOM-WEIGHT 2D READERS (S net)'), ('D2_GATE4', "DRY TEST 5: the painter lab'S EXISTING 2D READERS (gate4 arm S = paint at real strength vs arm R = real ink), cell 1B, their own training half (SEEN)")):
    say(''); say(nm); o = f'{F}/dry/OUT_{k}.json'; z = f'{F}/dry/{k}.npz'
    if not os.path.exists(o): say('  ' + N.get(f'{k}_missing', 'not finished by the deadline (the Mac was saturated; background priority as required)')); continue
    Q = json.load(open(o)); M = json.loads(str(np.load(z)['meta'])); O = Q['blocks']['PHerc0814'][Q['weighting']]
    say(f"  {O['letters']} letters, {O['places']} places ({O['eff_places']:.1f} effective), P {O['readers_P']} / R {O['readers_R']} readers, {'paired' if O['paired'] else 'unpaired'}")
    say(f"  P {f3(O['P'])} | R {f3(O['R'])} | P - .8R {f3(O['P_minus_08R'])} | power {100 * O['power']['same_places']:.0f} % / {100 * O['power']['unrelated_places']:.0f} % -> '{Q['word']}'{Q['why']} (DRY; decided by {O['decided_by'][:60]})")
    for h in ('mix', 'letters', 'places'):
        if h != Q['weighting']: B = Q['blocks']['PHerc0814'][h]; say(f"     report-only weighting {h}: R {f3(B['R'])} | P - .8R {f3(B['P_minus_08R'])}")
    say(f"  G0 equality with lab place: {'EXACT' if M['g0_equal'] else 'NOT EXACT ' + str(M['g0_maxdiff'])}; box check {M['box_check']:.1e}; {M['letters']} letters in {M['windows']} windows; {M['seconds_total']:.0f} s in all")
    say(f"  seconds per reader: {M['seconds_per_reader']}"); [say('  ' + x) for x in N.get(k, [])]
    J[k] = dict(out=Q, meta=M)
say(''); say('DRY TEST 6: REFUSALS AND GUARDS (code/make_refusal_inputs.py; made-up inputs; dry/CHECKS.txt)')
C_ = open(f'{F}/dry/CHECKS.txt').read().splitlines(); i0 = next(i for i, x in enumerate(C_) if x.startswith('== refusals')); i1 = next(i for i, x in enumerate(C_) if x.startswith('== rule59'))
[say('  ' + x.rstrip()[:240]) for x in C_[i0 + 1:i1]]; say('  (full replay: ' + C_[0] + '; ' + C_[-1] + ')')
say(''); say("DRY TEST 7: the painter lab'S FILED STEP-2 SCORER proof3d.py (fddc56d9) AGAINST finish_score (code/cross_proof3d.py; made-up scores AND made-up letter structure, every cell reads every letter; PAIRS_P2 not opened)")
[say('  ' + x.rstrip()[:330]) for x in open(f'{F}/dry/cross_proof3d/CROSS_PROOF3D.txt').read().splitlines()[1:] if x.strip()]
say(''); say('TIMING'); [say('  ' + x) for x in N['timing']]
say(''); say('WHAT IT MEANS'); [say('  ' + x) for x in N['what_it_means']]
say(''); say('CAVEATS'); [say('  ' + x) for x in N['caveats']]
say(''); say('HYGIENE (RESULT_HYGIENE.md bc06f1b9)'); [say('  ' + x) for x in N['hygiene']]
say(''); say('REVIEW'); [say('  ' + x) for x in N['review']]
say(''); say('HAND-OVER'); [say('  ' + x) for x in N['handover']]
files = ['PREREG_FINISH.md', 'NOTES_FINISH.md', 'DECLARE_TEMPLATE.json', 'NARRATIVE.json', 'INPUTS.txt', 'run_dry.sh', 'run_d2c.sh', 'dry/CHECKS.txt', 'dry/CROSS_RULE59.txt', 'dry/cross_proof3d/CROSS_PROOF3D.txt', 'dry/cross_proof3d/CROSS_PROOF3D.json'] + sorted(os.path.relpath(p, F) for p in glob.glob(f'{F}/dry/*.npz') + glob.glob(f'{F}/dry/*.json') + glob.glob(f'{F}/logs/skeptic/*'))
say(''); say('FILES (md5; logs/LEDGER.txt is a running log and is not pinned)'); J['files'] = {}
for p in files:
    if os.path.exists(f'{F}/{p}'): J['files'][p] = md5f(f'{F}/{p}'); say(f'  {p} {J["files"][p]}')
say(''); say('REPLAY (from LABS/LAB_PURITY_0211/finish; python = python -I -B, nice -n 17 taskpolicy -b, OMP 2)')
[say('  ' + x) for x in N['replay']]
open(f'{F}/FINISH_RESULT.txt', 'w').write('\n'.join(L) + '\n'); json.dump(J, open(f'{F}/FINISH_RESULT.json', 'w'), indent=1)
print('FINISH_RESULT.txt', md5f(f'{F}/FINISH_RESULT.txt'), 'FINISH_RESULT.json', md5f(f'{F}/FINISH_RESULT.json'))
