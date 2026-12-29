"""lab c6t audit_c6t.py: C6T's (c1) CHECK AT P_typ, the test rulesf7d33 section 4. CPU, Mac, training side (P4B hosts, HOSTS_P4M) only, report-only. New file; lab c6's code is imported READ-ONLY and md5-pinned.
C6T = T1R0 plus painted neighbours at P_FE3 = P_typ, the same build as C6 (train3c6 2b10a508 + c6dial fe209731, F_FE3 = T1R0's 1.6279, (274b) b16b0a05 strict neighbour rule). Target: ring_ink 0.306 +- 0.03, the half's
  typical letter ((274c) d42742ae; half [0.278, 0.334]).
P_typ: read from lab c6's filed c1 output out/C6_C1.json (md5 3ce0b7cb asserted): P_typ = 0.299, the P_FE3 at which (c1)'s calibration curve (s511 pair draws k 50 000-50 499, 2 000 letters per point) reads 0.306.
  P_typ is NOT recalibrated, re-interpolated or tuned here; the check reads it once.
THE CHECK (fixed here, before any number): audit_c6.py 18074be3's own World build, self-check (k = 0, 1, 2 byte-equal to z.at(k), else STOP), run_pass and ringpart, UNCHANGED, on independent draws k = 0..999
  (4 000 letters; no draw shared with the calibration) at P_FE3 = P_typ, F = T1R0's for letters and neighbours. PASS iff |ring_ink - 0.306| <= 0.03. Wilson 95 % and place-bootstrap 95 % (4 000 draws, seed 59,
  places = host windows) reported beside, no gate. Beside, no gate: BASICS rule (2) and rule (1) shares on the same letters (ringpart's own fields).
KNOWN-BAD (no new run; the same gate applied to lab c6's filed rings, both must be flagged, i.e. fall outside 0.306 +- 0.03): C6_C0 662f6c4d's ring at P_FE3 0 (0.089) and C6_C1 3ce0b7cb's check ring at P* 0.505
  (0.468). If either were not flagged the gate would be broken: STOP.
OUTPUT: OUT.json carries P_star = P_typ, neigh = 'strict', PASS, SMOKE in the fields audit_c6.py's (e) part and b1_check.py read, so (e) and (b1) at P_typ run on lab c6's checked code unchanged, fed by this file
  (they refuse unless PASS is True and neigh is strict). P_star here MEANS P_typ (C6T's P_FE3); it is not (c1)'s 0.450-target P*.
SMOKE: env C6_SMOKE=1 runs the check on k = 90 000..90 003 (audit_c6's smoke range) as a code test; output says SMOKE, gate not read.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
C6C = 'LABS/c6/code'
PIN = {f'{C6C}/audit_c6.py': '18074be33a468b7be70e8970be49e7c4', f'{C6C}/train3c6.py': '2b10a50834c9365a51bc0eb4ed271364', f'{C6C}/c6dial.py': 'fe209731e053ca66d95b4d8b25dc95ba'}
C1_MD5, C0_MD5 = '3ce0b7cbdc414f79efa1a3c3f6961026', '662f6c4de3e349956418fa8bd54f8583'
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path.insert(0, C6C)
_argv = sys.argv; sys.argv = [sys.argv[0]]; import audit_c6 as AC; sys.argv = _argv
TARGET_T, TOL = 0.306, 0.03
gate = lambda r: abs(r - TARGET_T) <= TOL
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'out')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True)
    p.add_argument('--c6c1', required=True); p.add_argument('--c6c0', required=True); a = p.parse_args(); a.todo, a.steps, a.dry, a.out_ = 'T1R0:511', 19200, False, a.out
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    md5f(a.c6c1) == C1_MD5 or sys.exit('REFUSED: not C6_C1 3ce0b7cb'); md5f(a.c6c0) == C0_MD5 or sys.exit('REFUSED: not C6_C0 662f6c4d')
    C1, C0 = json.load(open(a.c6c1)), json.load(open(a.c6c0)); C1['PASS'] is True and C1['neigh'] == 'strict' and not C1['SMOKE'] or sys.exit('REFUSED: C6_C1 not a strict deciding PASS')
    PT = float(C1['P_typ']); PT == 0.299 or sys.exit(f'REFUSED: P_typ {PT} is not the filed 0.299')
    kb = dict(c0_ring_P0=C0['c0']['ring'], c1_ring_Pstar=C1['check']['ring'], P_star_c6=C1['P_star']); kb['flagged'] = (not gate(kb['c0_ring_P0'])) and (not gate(kb['c1_ring_Pstar'])); kb['flagged'] or sys.exit('STOP: known-bad not flagged: the gate is broken')
    AC.R2.F0.m0_check(); md5f(a.cfile) == AC.R2.CF_MD5 or sys.exit('REFUSED: not C_PUBF_M'); md5f(a.hosts) == AC.R2.mcell.CELLS[AC.R2.CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    t0 = time.time(); W = AC.World(a); FT = W.F; print('built c1t F_T', FT, 'neigh strict', round(time.time() - t0), 's', flush=True); sc = W.selfcheck(); print('selfcheck PASS', flush=True)
    r = AC.run_pass(W, AC.K_CHECK, PT, FT, FT, dose=False); R = AC.ringpart(r['L']); R['gate'] = gate(R['ring']); R['neighbours'] = sum(x['role'] == 'n' for x in r['FL'])
    R['flog_all_F_T'] = all(x['F'] == FT for x in r['FL']); R['letters_logged'] = sum(x['role'] != 'n' for x in r['FL'])
    O = dict(tool='audit_c6t.py', part='c1t', arm='C6T', filed='(275) 042f7d33 4; (274) cd113b9a 3; (274b) b16b0a05; (274c) d42742ae', neigh='strict', F_T=FT, target=TARGET_T, tol=TOL, selfcheck=sc,
             P_typ=PT, P_star=PT, P_star_note='P_star here = P_typ, C6T\'s P_FE3 (read by audit_c6 (e) and b1_check); not (c1)\'s 0.450-target P*', P_typ_source=dict(file='c6/out/C6_C1.json', md5=C1_MD5, calibration=C1['calibration']),
             known_bad=kb, check=dict(k=[AC.K_CHECK.start, AC.K_CHECK.stop]) | R, PASS=bool(R['gate']),
             code={'audit_c6t.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()} | AC.T6.code(), inputs=dict(cfile=md5f(a.cfile), hosts=md5f(a.hosts), c6c1=C1_MD5, c6c0=C0_MD5))
    O['SMOKE'] = AC.SMOKE; O['sec'] = time.time() - t0; json.dump(O, open(a.out + '.tmp', 'w'), indent=1, default=float); os.replace(a.out + '.tmp', a.out)
    print(f"C1T {'PASS' if O['PASS'] else 'FAIL'} P_typ {PT} ring {R['ring']:.4f} wilson {R['ring_wilson95']} place {R['ring_place95']} n {R['n']} places {R['places']} neighbours {R['neighbours']} known-bad flagged {kb['flagged']} smoke {AC.SMOKE}", a.out, md5f(a.out), flush=True)
