""""""
import sys, json, os, subprocess, glob; H = 'LABS/diverse_v3/v3b'; sys.path.insert(0, H); import nd_noise as N
s = sys.argv[1]; half = dict(A='P4B', B='P4A')[s]; O = f'{H}/../out'; vt = dict(A='V3F_A_v2c2off', B='V3CAL_B_v2c2off')[s]
T = [(vt, t) for t in dict(A=['V3CAL_A_dt2', 'V3CAL_A_dt4', 'V3F_A_wa1', 'V3F_A_dt2wa1', 'V3F_A_dg3', 'V3F_A_sv4', 'V3F_A_hh15', 'V3M_A_txgd', 'V3M_A_sfP4', 'V3M3_A_sf2t2', 'V3C_A_cmb1', 'V3C_A_cmb7', 'V3P_A_cmb7sc'], B=['V3CAL_B_dt2', 'V3CAL_B_dt4', 'V3C_B_cmb1', 'V3C_B_cmb7', 'V3P_B_cmb7sc'])[s]] + [(f'FRv2_{s}', f'V3FR_{s}_cmb7sc')]
for a, t in T:
    f = f'{H}/noise/ND_{t}_vs_{a}.json'; r = subprocess.run([sys.executable, '-I', '-B', f'{H}/nd_table.py', half, a, t, f], env=dict(os.environ, ND_OUT=O), capture_output=True, text=True)
    if r.returncode: print(t, 'nd_table failed', r.stderr[-200:]); continue
    J = json.load(open(f)); live = [x for x in J['flags'] if not x.startswith(N.WD)]; va = f'{H}/../../diverse/out/VIEWS_{s}2off.json' if a.startswith('FR') else f'{O}/VIEWS_{a}.json'; R = N.check(f, va, f'{O}/VIEWS_{t}.json')
    r3 = [x for x in live if x.startswith('context') or 'cut share' in x]; r4 = [x for x in live if x.startswith(('nn_', 'near'))]; c = [(x, p) for x, p, k in R if k]
    print(f"{t:18s} filed R1-R3 {'pass' if not [x for x in live if x not in r4] else 'FAIL'} | noise-aware {'pass' if not c and not r3 else 'FAIL'} {c[:5]}{'...' if len(c) > 5 else ''} {r3} | R4 {r4 or 'no flag'} | softened {[(x, p) for x, p, k in R if not k]}", flush=True)
