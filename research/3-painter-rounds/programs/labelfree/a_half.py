"""lab labelfree copy of p4tune a_p4b.py 67b1ac7b with the HALF as an argument (only change; P4A only with --after-launch, (265) 7 / (270) 2 E0 beside). lab p4tune: PUBF-A's number ((259) 2fb9a889 sections 2 and 6: 'A comes from P4B's host papyrus'). METHOD A = (240)'s host rule R2 INVGREY, by host_p4.py db460bcc's OWN lines (copied, P4B only):
host.py bf259d46's stats_window(), imported UNCHANGED, on each P4B window of P4_INDEX a0669030 (half == 'P4B', not dropped; 17 x 1024 x 1024 CT + papyrus only; no label, no teacher; P4A is never read);
place value = mean over its windows (place = MANIFEST_V5's comp); half value = mean over places; A = FIT_v2in f11e56fd's R2: G8 = a / HG, G9_o = a_o / HG, G5 / G6 = R1's constants.
GUARD ((259) 2, fixed before the number): if |A.G8 / M0.G8 - 1| <= 0.10, PUBF-A is not run ('A matches M0'). Else PUBF-A = PUBF-C's knob with F_FE3 = 1.36 x A.G8 / M0.G8 (no new code).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, hashlib
LB = 'LABS/'; HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'; sys.path.insert(0, HERE)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
PIN = {f'{HERE}/host.py': 'bf259d46b0e55d201c82eeaa17cd0319', f'{OUT}/FIT_v2in.json': 'f11e56fdaa2d7323cea8c1e1ff9c776a', f'{LB}/p4build/P4_INDEX.json': 'a06690308c52b2755722f2bf3a5814db', f'{HERE}/host_p4.py': 'db460bcc0d4db0efea9f880f65311d8b'}
for f, m in PIN.items(): md5f(f) == m or sys.exit(f'REFUSED: {f} is not {m}')
import numpy as np
import host as HO
M0 = {'G5': 1380.5114741012742, 'G6': 198 / 449, 'G8': 0.11015919997499535}; F_FE3_M0 = 1.36
if __name__ == '__main__':
    half, out = sys.argv[1], sys.argv[2]; half in ('P4A', 'P4B') or sys.exit('HALF'); half == 'P4A' and '--after-launch' not in sys.argv and sys.exit('REFUSED: P4A after launch only'); os.path.exists(out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15')
    J = json.load(open(f'{LB}/p4build/P4_INDEX.json')); MF = {q['win']: q['comp'] for q in json.load(open('DISK/paris4_places/build/pack/MANIFEST_V5.json'))['windows']}; P = json.load(open(f'{OUT}/FIT_v2in.json'))['params']['R2']
    W = [w for w in J['windows'] if w['half'] == half and not w['dropped']]; pl = {}
    for w in W:                                                                                  # host_p4.py's loop, unchanged
        pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool); miss = np.unpackbits(np.load(w['sv'].replace('_sv.npy', '_miss.npy')), axis=-1).astype(bool)
        (miss & pap).any() and sys.exit(f"{w['win']}: missing CT on papyrus")
        st = HO.stats_window(np.load(w['sv'], mmap_mode='r'), pap)
        if st is not None: pl.setdefault(MF[w['win']], []).append(st)
    H = {k: float(np.mean([np.mean([s[k] for s in L]) for L in pl.values()])) for k in ('HG', 'SC', 'TX')}
    A = {k: (P[k] / H['HG'] if k in ('G8', 'G9-1', 'G9+0', 'G9+1', 'G9+2') else P[k]) for k in P}
    rel = A['G8'] / M0['G8'] - 1; skip = abs(rel) <= 0.10
    R = dict(C=dict(G8=A['G8']), half=half, windows=len(W), windows_with_tiles=sum(len(L) for L in pl.values()), places=len(pl), host=H, A=A, M0=M0, guard=dict(rel_G8_vs_M0=rel, tol=0.10, A_matches_M0=skip),
             F_FE3_PUBFA=None if skip else F_FE3_M0 * A['G8'] / M0['G8'], code={'a_p4b.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()})
    json.dump(R, open(out + '.tmp', 'w'), indent=1); os.replace(out + '.tmp', out)
    print('A P4B', 'HG', round(H['HG'], 3), 'A.G8', round(A['G8'], 5), 'vs M0', round(rel, 4), 'A matches M0 (not run)' if skip else f"PUBF-A F_FE3 {R['F_FE3_PUBFA']:.6f}", out, flush=True)
