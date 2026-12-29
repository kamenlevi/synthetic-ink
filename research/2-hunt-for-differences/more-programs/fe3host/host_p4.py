"""lab fe3host, (240) A1 section 3: METHOD A's Paris4 predictions. host.py bf259d46's stats_window(), imported UNCHANGED, on each Paris4 window of a half (17 x 1024 x 1024 CT + papyrus only;
no label, no teacher); place value = mean over its windows (place = the P4 pack's MANIFEST comp); half value = mean over places. A = R2 INVGREY with FIT_v2in.json f11e56fd's frozen parameters:
G8 = a / HG, G9_o = a_o / HG, G5 and G6 = R1's constants. Writes out/A_P4.json (per half: HG, SC, TX, places, windows, A predictions) and out/CONFIG_P4.json for compare.py
"""
import os, sys, json
LB = 'LABS/'; HERE = f'{LB}/fe3host'; OUT = f'{HERE}/out'; sys.path.insert(0, HERE)
import numpy as np
import host as HO
def md5f(f): import hashlib; return hashlib.md5(open(f, 'rb').read()).hexdigest()
PIN = {f'{HERE}/host.py': 'bf259d46b0e55d201c82eeaa17cd0319', f'{OUT}/FIT_v2in.json': 'f11e56fdaa2d7323cea8c1e1ff9c776a', f'{LB}/p4build/P4_INDEX.json': 'a06690308c52b2755722f2bf3a5814db'}
M0 = {'G5': 1380.5114741012742, 'G6': 198 / 449, 'G8': 0.11015919997499535, 'G9-1': 0.04183363514292562, 'G9+0': 0.06735124336705779, 'G9+1': 0.08048126968354262, 'G9+2': 0.06718509233493412}          # TARGETS_REPRODUCED 5a5cb67b
def seal():
    """the checker 14:42 (b), condition (3): after methodB 'targets B / VC' and BEFORE any truth exists, file out/CONFIG_MD5S.json = md5s of A_P4, CONFIG_P4 and every B / B-VC target file it names"""
    C = json.load(open(f'{OUT}/CONFIG_P4.json')); F = [f'{OUT}/A_P4.json', f'{OUT}/CONFIG_P4.json'] + [c[k] for c in C['halves'].values() for k in ('B', 'BVC')]
    T = [c['truth'] for c in C['halves'].values()]; [os.path.exists(t) and sys.exit(f'{t} exists: the seal must come BEFORE any truth') for t in T]
    os.path.exists(f'{OUT}/CONFIG_MD5S.json') and sys.exit('CONFIG_MD5S.json exists; not overwritten'); [os.path.exists(f) or sys.exit(f'{f} missing') for f in F]
    json.dump({f: md5f(f) for f in F}, open(f'{OUT}/CONFIG_MD5S.json', 'w'), indent=1); print('CONFIG_MD5S.json', md5f(f'{OUT}/CONFIG_MD5S.json'), json.dumps({os.path.basename(f): md5f(f) for f in F}))
if __name__ == '__main__' and sys.argv[1:] == ['seal']: seal(); sys.exit(0)
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 10 or sys.exit('run at nice >= 10')
    for f, m in PIN.items(): md5f(f) == m or sys.exit(f'{f} is not {m}')
    J = json.load(open(f'{LB}/p4build/P4_INDEX.json')); MF = {q['win']: q['comp'] for q in json.load(open('DISK/paris4_places/build/pack/MANIFEST_V5.json'))['windows']}; P = json.load(open(f'{OUT}/FIT_v2in.json'))['params']['R2']; R = {}
    for half in ('P4A', 'P4B'):
        W = [w for w in J['windows'] if w['half'] == half and not w['dropped']]; pl = {}
        for w in W:
            pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool); miss = np.unpackbits(np.load(w['sv'].replace('_sv.npy', '_miss.npy')), axis=-1).astype(bool)
            (miss & pap).any() and sys.exit(f"{w['win']}: missing CT on papyrus")          # the checker 16:34: STOP on (miss & pap); A = R2 uses HG only, which is the papyrus-px profile mean (X[:, m]); off-papyrus missing px never enter it
            st = HO.stats_window(np.load(w['sv'], mmap_mode='r'), pap)
            if st is not None: pl.setdefault(MF[w['win']], []).append(st)
        H = {k: float(np.mean([np.mean([s[k] for s in L]) for L in pl.values()])) for k in ('HG', 'SC', 'TX')}
        A = {k: (P[k] / H['HG'] if k in ('G8', 'G9-1', 'G9+0', 'G9+1', 'G9+2') else P[k]) for k in P}
        R[half] = dict(windows=len(W), windows_with_tiles=sum(len(L) for L in pl.values()), places=len(pl), host=H, A=A); print(half, json.dumps(R[half]), flush=True)
    json.dump(dict(code=md5f(os.path.abspath(__file__)), halves=R), open(f'{OUT}/A_P4.json', 'w'), indent=1)
    C = dict(M0=M0, C_sizes=[15, 40], halves={h: dict(truth=f'{OUT}/T_P4_HAND_{h}.json', B=f'{OUT}/T_P4_B_{h}.json', BVC=f'{OUT}/T_P4_VC_{h}.json', A=R[h]['A']) for h in R})
    json.dump(C, open(f'{OUT}/CONFIG_P4.json', 'w'), indent=1); print('A_P4.json', md5f(f'{OUT}/A_P4.json'), 'CONFIG_P4.json', md5f(f'{OUT}/CONFIG_P4.json'))
