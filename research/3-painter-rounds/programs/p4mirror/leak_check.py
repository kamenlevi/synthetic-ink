"""
Asserted by WINDOW NAME against SPLIT_P4 930fdc6f cell P4A (test = half P4A) and P4_INDEX_v2 fd7f84ec (half). P4A letters = LAB's PLACES_P4_letters 69ce2343 'P4A' list (window names only are read).
"""
import sys, json, hashlib, numpy as np
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
F = 'LABS/first_painters/data/teach/paris4'; LB = 'LABS/p4build'; M = 'LABS/p4mirror'
PINS = {f'{LB}/SPLIT_P4.json': '930fdc6fdc6e9462e50e9967dacc7671', f'{LB}/P4_INDEX_v2.json': 'fd7f84ecaa9ac93ce8a3ded547a7fb09', f'{LB}/PLACES_P4_letters.npz': '69ce234394fe7e3f73990f6ed4f009b7',
        f'{F}/kits/kit_P4A/KIT_P4.json': '122a3561171468dec1fb0619f2159a2b', f'{F}/items/ITEMS3_P4A.npz': 'dPLACE_G8dc34d92a42c978951ea58aaff93', f'{M}/big/HOSTS_P4M.npz': '44d5a369fed4ccd6b6ce1483e554a3f4',
        f'{M}/big/T_P4_VC_P4B.json': 'cd2ef46231bf393febfba976e37e91d3'}
for p, h in PINS.items(): assert md5f(p) == h, f'pin {p}'
SP = json.load(open(f'{LB}/SPLIT_P4.json'))['cells']['P4A']; TEST = set(SP['test']); half = {w['win']: w['half'] for w in json.load(open(f'{LB}/P4_INDEX_v2.json'))['windows']}
LET = json.loads(str(np.load(f'{LB}/PLACES_P4_letters.npz', allow_pickle=False)['letters'])); P4A_LET_WIN = {e['n'] for e in LET['P4A']}
R, ok = {}, True
def chk(name, wins):
    global ok; wins = set(wins); bad_half = sorted(w for w in wins if half.get(w) != 'P4B'); bad_test = sorted(wins & TEST); bad_let = sorted(wins & P4A_LET_WIN)
    p = not bad_half and not bad_test and not bad_let; ok &= p; R[name] = dict(PASS=p, windows=len(wins), not_half_P4B=bad_half[:5], in_P4A_test=bad_test[:5], holds_P4A_letter_window=bad_let[:5]); print(name, 'PASS' if p else 'FAIL', len(wins), 'windows', flush=True)
ST = json.load(open(f'{F}/kits/kit_P4A/STORES.json'))['stores']; kw = sorted(ST, key=lambda w: ST[w][1]); chk('kit_P4A (pod kit) windows', kw)
MJ = json.load(open(f'{F}/kits/kit_P4A/MANIFEST_V5.json'))['windows']; chk('kit_P4A MANIFEST rows', [w['win'] for w in MJ])
I = np.load(f'{F}/items/ITEMS3_P4A.npz', allow_pickle=False); c = list(I['cols']); it = I['items']; chk('ITEMS3_P4A source windows', [kw[i] for i in it[:, c.index('win')]]); chk('ITEMS3_P4A host windows', [kw[i] for i in it[:, c.index('host')]])
H = np.load(f'{M}/big/HOSTS_P4M.npz', allow_pickle=False); chk('HOSTS_P4M host windows', [str(w) for w in H['host']]); R['HOSTS_P4M hosts in kit_P4A'] = bool(set(str(w) for w in H['host']) <= set(kw)); ok &= R['HOSTS_P4M hosts in kit_P4A']
T = json.load(open(f'{M}/big/T_P4_VC_P4B.json')); chk('T_P4_VC_P4B windows (C sample source)', T['windows']); R['T_P4_VC_P4B half'] = T['half']; ok &= T['half'] == 'P4B'
if len(sys.argv) > 2:
    Cm = json.load(open(sys.argv[2])); R['C file'] = dict(path=sys.argv[2], md5=md5f(sys.argv[2])); chk('C_PUBF_M letter windows', [l['window'] for l in Cm['sample']['letters']])
R['kit_P4A test_windows_in_kit field'] = json.load(open(f'{F}/kits/kit_P4A/KIT_P4.json'))['test_windows_in_kit']; ok &= R['kit_P4A test_windows_in_kit field'] == 0
R['note'] = 'Pools: train3p4m / train3p40m / train3p4fm build every Paris4 pool from the kit passed (world_p4m asserts the kit md5 and that no kit window is in the cell test list); route B pools are PUB / MB-0B unchanged.'
R['ALL_PASS'] = ok; json.dump(R, open(sys.argv[1], 'w'), indent=1); print('ALL', 'PASS' if ok else 'FAIL')
