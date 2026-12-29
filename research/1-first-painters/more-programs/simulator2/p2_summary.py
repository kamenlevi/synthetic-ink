"""lab sim2: prints the blind P2 lines from out/p2/p2sim_<cell>.json and out/p2/p2probe_<cell>.json (no computing beyond means; report-only)."""
import json, os, sys
SUF = sys.argv[1] if len(sys.argv) > 1 else ''                                                      # '' = the 13:58 P2 files; '_s2' = released same-scroll P2
import numpy as np
L2 = 'LABS/LAB_SIM2_0211'; CAP = {'1B': ('0814', '.068'), '0B': ('0139', '.170')}
f3 = lambda t: f'{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]'
print('P2 (real grain, lab p2) against today\'s paint at the scroll\'s cap, SAME crops (160 a cell), same place split; fitted on P2T crops, read on P2R crops of the other part.')
for c in ('1B', '0B'):
    sc, st = CAP[c]; print(f'  {c} = {sc} at {st}:')
    p = f'{L2}/out/p2/p2sim_{c}{SUF}.json'
    if os.path.exists(p):
        R = json.load(open(p)); ln = R['lines']; k = [x for x in ln if x.startswith('today')][0]; d = list(R['paired'].values())[0]
        print(f'    F1 (linear observer): today {f3(ln[k])} | P2 {f3([v for k_, v in ln.items() if k_.startswith('fitted on')][0])} | P2 minus today {f3(d)}')
    else: print('    F1: not run')
    p = f'{L2}/out/p2/p2probe_{c}{SUF}.json'
    if os.path.exists(p):
        R = json.load(open(p)); ds = []
        if os.path.exists(f'{L2}/out/p2/p2probe_{c}{SUF}_more.json'): R['enc'].update(json.load(open(f'{L2}/out/p2/p2probe_{c}{SUF}_more.json'))['enc'])     # replication seeds 9920-9923 (14:1x), all reported
        for e, v in R['enc'].items():
            ds.append(v['P2 minus today']['mean_ci'][0]); print(f'    probe {e} (untrained net): today {f3(v["today"]["mean_ci"])} | P2 {f3(v["P2"]["mean_ci"])} | P2 minus today {f3(v["P2 minus today"]["mean_ci"])}')
        print(f'    probe, mean of P2 minus today over {len(ds)} untrained nets: {np.mean(ds):+.4f} (range {min(ds):+.4f} to {max(ds):+.4f})')
        for ck in ('cue, read by the P2T-fitted probe', 'cue on itself'):
            cs = [v[ck]['mean_ci'] for v in R['enc'].values() if ck in v]
            if cs: print(f'    probe, {ck} (cue-only crops: no paint, grain from bare papyrus): ' + ' / '.join(f'{c_[0]:+.4f}' for c_ in cs) + f' | mean {np.mean([c_[0] for c_ in cs]):+.4f}; ranges above 0: {sum(c_[1] > 0 for c_ in cs)} of {len(cs)}')
    else: print('    probe: not run')
    q = f'{L2}/out/p2/p2sim_{c}{SUF}.json'
    if os.path.exists(q):
        ln = json.load(open(q))['lines']
        for k_, v in ln.items():
            if 'read on C2' in k_: print(f'    F1 {k_}: {f3(v)}')
D = {}
for c in ('1B', '0B'):
    R = {}
    for f in (f'{L2}/out/p2/p2probe_{c}{SUF}.json', f'{L2}/out/p2/p2probe_{c}{SUF}_more.json'):
        if os.path.exists(f): R.update(json.load(open(f))['enc'])
    D[c] = {e: v['P2 minus today']['mean_ci'][0] for e, v in R.items()}
if D.get('0B') and D.get('1B'):
    com = [e for e in D['0B'] if e in D['1B']]; dd = np.array([D['0B'][e] - D['1B'][e] for e in com])
    print(f'  same untrained nets in both cells ({len(com)}): 0139 minus 0814 of (P2 minus today): mean {dd.mean():+.4f}, min {dd.min():+.4f}, max {dd.max():+.4f}; 0139 larger in {(dd > 0).sum()} of {len(com)} (ties: {(dd == 0).sum()})')
