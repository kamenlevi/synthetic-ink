"""lab difftable: the two-seed verdict of the test rules / (199) 4 from two TABLE v2 json files (seed 512 and seed 511) of ONE version. Read-only; prints and writes out/VERDICT_<V>.txt.
Per row: PROVEN RED = red on both seeds AND the row gates (CONTROLS_v2: null passed, some plant WORKS, none BLIND); MATERIAL = outside real's band by more than its half-width on both seeds ((198) 3, first arm);
STRUCTURAL rows (exact targets): red on both seeds = PROVEN (deterministic; the judge to confirm, PF0); every other red = UNPROVEN (reported, not a fix target). GREEN = no difference shown at real's 99 % resolution.
"""
import json, sys, hashlib, os
OUT = 'LABS/difftable/out'; md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
V = sys.argv[1]; F = {s: f'{OUT}/TABLE_{V}_{s}.json' for s in (512, 511)}; T = {s: json.load(open(f)) for s, f in F.items()}
(T[512]['code'] == T[511]['code'] and T[512]['bands'] == T[511]['bands'] and T[512]['module_md5'] == T[511]['module_md5']) or sys.exit('the two seeds differ in code / bands / module')
L = [f'VERDICT {V}: {T[512]["module"]} {T[512]["module_md5"]} mode {T[512]["mode"]}; difftable {T[512]["code"]}; bands {T[512]["bands"]}; tables 512 {md5(F[512])}, 511 {md5(F[511])}; combine.py {md5(os.path.abspath(__file__))}',
     'GREEN = no difference shown at real\'s 99 % resolution (not "identical").', '']
R5, R1 = ({r['row']: r for r in T[s]['rows']} for s in (512, 511)); cnt = {}
for nm, a in R5.items():
    b = R1[nm]; red2 = a['word'] == 'RED' and b['word'] == 'RED'; anyred = a['word'] == 'RED' or b['word'] == 'RED'; st = a['status']
    if not anyred: v = 'GREEN (both seeds)'
    elif red2 and st.startswith('STRUCTURAL'): v = 'PROVEN RED (structural)'
    elif red2 and st.endswith('[gates]'): v = 'MATERIAL PROVEN RED' if a['material'] and b['material'] else 'PROVEN RED, not material'
    elif red2: v = 'UNPROVEN RED (red on both seeds; row does not gate: ' + st + ')'
    else: v = 'UNPROVEN RED (red on one seed only)'
    cnt[v.split(' (')[0]] = cnt.get(v.split(' (')[0], 0) + 1
    f_ = lambda r: f'{r["paint"]:+.4f}' if isinstance(r['paint'], (int, float)) else str(r['paint'])
    bd = a['band'] if isinstance(a['band'], str) else f'{a["band"][0]:+.4f} [{a["band"][1]:+.4f}, {a["band"][2]:+.4f}]'
    L.append(f'{v:40s} | {nm:58s} | 512 {f_(a)} {a["word"]} | 511 {f_(b)} {b["word"]} | real {bd} | control {st}' + (f' | fix pins from: {a["fix_pins_from"]}' if anyred else ''))
L += ['', 'counts: ' + json.dumps(cnt), 'POD GATE (from FE3; (198) 5): no MATERIAL PROVEN RED row (+ controls passed + (197) depth gate, the latter the painter lab\'s): ' + ('PASS' if not any(l.startswith('MATERIAL PROVEN RED') or l.startswith('PROVEN RED (structural)') for l in L) else 'FAIL')]
open(f'{OUT}/VERDICT_{V}.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'VERDICT_{V}.txt {md5(f"{OUT}/VERDICT_{V}.txt")}')
