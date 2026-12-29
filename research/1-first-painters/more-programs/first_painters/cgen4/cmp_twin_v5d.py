import json, sys
D = 'LABS/first_painters/data/cgen4/adapter_dry/crops_'
L = {k: json.load(open(f'{D}{k}.json')) for k in ('obs_v5d_ink', 'obs_twin_v5d_ink', 'obs_v5d_blank', 'obs_twin_v5d_blank')}
K = lambda r, o=(): {k: v for k, v in r.items() if k not in o}
for c in ('ink', 'blank'):
    a, b = L[f'obs_v5d_{c}']['rows'], L[f'obs_twin_v5d_{c}']['rows']; rb = lambda R: [K(r) for r in R if r['kind'] != 'synth']; syn = lambda R, k=None: [K(r, ('uid', 'k')) for r in R if r['kind'] == 'synth' and (k is None or r['k'] == k)]
    print(c, '| real + blank crops identical (bytes, masks, centres, probe features):', rb(a) == rb(b), len(rb(a)), '| placement 0 == obs_v5d draw:', syn(a) == syn(b, 0), len(syn(a)), '| extra placements:', sum(r['k'] == 1 for r in b if r['kind'] == 'synth'))
i, j = L['obs_twin_v5d_ink']['rows'], L['obs_twin_v5d_blank']['rows']; print('real + blank identical between ink and blank runs:', [K(r) for r in i if r['kind'] != 'synth'] == [K(r) for r in j if r['kind'] != 'synth'])
q = lambda R: [(r['uid'].split('|syn|')[-1], r['ci'], r['cy'], r['cx'], r['src'], r['try_']) for r in R if r['kind'] == 'synth']; print('same accepted tries / spots ink vs blank:', q(i) == q(j)); print(' ink  ', q(i)); print(' blank', q(j))
for k, v in L.items(): print(k, {a: sum(w[a] for w in v['rej'].values()) for a in ('syn_no_place', 'syn_no_unit', 'syn_bin_mismatch', 'syn_no_crop', 'syn_b_mismatch')}, v['gen'])
