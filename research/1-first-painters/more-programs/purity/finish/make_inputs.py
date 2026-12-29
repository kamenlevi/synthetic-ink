"""lab finish: write INPUTS.txt (every file the check needs, with md5, and the exact replay commands) for the checker. Report-only."""
import hashlib, os
F = 'LABS/LAB_PURITY_0211/finish'; FA = 'LABS/first_painters/'; EX = 'LABS/checks/work/deliver_v8/preregs'
HALO, PLACE = 'LABS/LAB_HALO_0211', 'LABS/LAB_HALO_0211/place'; G4 = f'{FA}/data/teach/gate4_set'; INK = 'DISK/prizes_renders/the painter lab/a3main/ink_1B'
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
G = [('lab finish code', [f'{F}/code/{n}' for n in ('finish_score.py', 'away_to_finish.py', 'finish_crops2d.py', 'finish_synth.py', 'away_synth_build.py', 'cross_rule59.py', 'cross_coverage.py', 'make_refusal_inputs.py', 'cross_proof3d.py', 'run_all_checks.sh', 'make_result.py', 'make_inputs.py')]),
     ('lab finish documents', [f'{F}/{n}' for n in ('PREREG_FINISH.md', 'NOTES_FINISH.md', 'DECLARE_TEMPLATE.json', 'run_dry.sh', 'run_d2c.sh', 'dry/CHECKS.txt', 'dry/CROSS_RULE59.txt', 'dry/cross_proof3d/CROSS_PROOF3D.txt')]),
     ('test fixtures (made up; named by path + md5 in the test declares)', [f'{F}/{n}' for n in ('dry/synth/FIXTURE_SOURCE.txt', 'dry/away_synth/FIXTURE_SOURCE.txt', 'dry/away_synth/SEED_CONDITION_FIXTURE.txt')] + ['LABS/LAB_SCALE_0211/SCALE_RESULT_45b2aeee.txt']),
     ('test rules read', [f'{EX}/{n}' for n in ('the test rules', 'the test rules', 'the test rules', 'the test rules', 'the test rules', 'the test rules')]),
     ('pinned code (read, never written)', [f'{FA}/code/proxy4/next/{n}' for n in ('glass33.py', 'away3d.py', 'rule59.py', 'proof3d.py')] + [f'{PLACE}/code/place_faces.py', f'{HALO}/code/halo_ctrl.py']),
     ('inputs of the 2D dry runs (training half of cell 1B)', [f'{HALO}/runs/halo_1B.npz', f'{HALO}/runs/maskx_1B.npz', f'{PLACE}/runs/place_1B.npz', f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', f'{INK}/INK.json', f'{INK}/ITEMS3_1B.npz']
      + [f'{G4}/G4__{a}__1B__s{s}.pt' for a in ('S', 'R') for s in (81, 82)])]
L = ['lab finish INPUTS for the checker CHECK. Report-only. Every path read in place; nothing written outside LABS/LAB_PURITY_0211/finish.', '']
for t, ps in G:
    L.append(t)
    for p in ps: L.append(f'  {md5f(p) if os.path.exists(p) else "MISSING                         "}  {p}')
    L.append('')
L += ['REPLAY (python = python -I -B; run as nice -n 17 taskpolicy -b with OMP_NUM_THREADS=2; from LABS/LAB_PURITY_0211/finish)',
      '  0. ALL CHECKS AT ONCE (about 1-3 min): zsh code/run_all_checks.sh  -> dry/CHECKS.txt (self-check, 9 synthetic words, away3d-format test under ADD and ADDC, 4 real-net dry runs, 8 refusal checks, rule59 cross-check)',
      '  1. synthetic inputs (seconds): python code/finish_synth.py dry/synth  (re-made after every change: arrays equal; declares name dry/synth/FIXTURE_SOURCE.txt by path + md5); S2B: case(letters(), .25, .03, .08, .03, "zero", 8611), added after S2\'s word (amendment 3)',
      '  2. converter test: python code/away_synth_build.py dry/away_synth; python code/away_to_finish.py dry/away_synth/FINISH_IN.npz --m-px 8 --P dry/away_synth:dry/away_synth/SEAL.json:XS --R dry/away_synth:dry/away_synth/SEAL.json:RP; then finish_score.py on it with dry/away_synth/DECLARE.json (ADD) and DECLARE_SEEDC.json (ADDC, fixture condition) --dry',
      '  3. tiny real-net runs (about 1 min each, 3.4 GB peak): LE_DIALS=LABS/first_painters/data/teach/dials python code/finish_crops2d.py 1B dry/tiny_g4.npz --limit 2 --P S:file:<G4__S__1B__s81.pt> --R S:file:<G4__R__1B__s81.pt>; (tiny_rand used HS:random:901 / HS:random:1 and peaked at 10.1 GB: do NOT replay it on the Mac CPU; S:random:901 / S:random:1 is the light equivalent)',
      '  4. D1 random readers (3+3 S nets, 40 letters; 2,937 s under saturation, about 9 min unloaded): run_dry.sh first step;  D2 gate4 S vs R (2+2 readers s81-82, first 12 letters; 320 s): run_d2c.sh; then finish_score.py dry/D?.npz dry/D?.declare.json dry/OUT_D? --dry',
      '  5. cross-check with the the painter lab way (seconds): python code/cross_rule59.py  (asserts finish_score ADD and ADDC == independent rule59 to 1e-12)',
      '  6. refusal inputs: python code/make_refusal_inputs.py (dry/refusals/); the commands are in code/run_all_checks.sh',
      '  8. against the painter lab\'s filed proof3d.py (seconds): python code/cross_proof3d.py dry/cross_proof3d  (made-up scores and letter structure; PAIRS_P2 not opened)',
      '  7. self-check: python -c "import sys; sys.path.insert(0, \'code\'); import finish_score as S; S.selfcheck()"']
open(f'{F}/INPUTS.txt', 'w').write('\n'.join(L) + '\n'); print('INPUTS.txt', md5f(f'{F}/INPUTS.txt'))
