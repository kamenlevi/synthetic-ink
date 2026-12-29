"""PLAN ONLY, nothing painted, no probe feature, no score: the placement loop of obs_twin_v5f.py on all 240 windows with the painter switched off (gen.plant zero_amp: the window stays as it is). The b-match is
therefore read on the unpainted window, so the accepted tries only approximate a real round's. Then the judge's own loo_jobs / loo_left count the training crops left, purge off and on. Split tag is not a round's.
"""
import sys, json, time, resource; S = 'LABS/first_painters/'; B = f'{S}/data/cbank/c3all_pm'; p = f'{S}/code/obs_twin_v5f.py'; t = open(p).read(); OUT = sys.argv[1]; N = sys.argv[2:]
import numpy as np, types; FJ = f'{S}/data/cgen4/pack_v1/FOLDS.json'
sys.argv = [p, '--d1root', f'{S}/data/d1merged2', '--split-tag', 'the painter lab-PLAN-NOT-A-ROUND', '--bank', B, '--sig', f'{B}/SIG.json', '--real-index', f'{B}/INDEX.json', '--config', f'{S}/data/cgen4/adapter_dry/PLAN_strict_pm.json', '--gen', f'{S}/code/cgen4/gen_cgen4_v2.py', '--blank-v2',
            '--record-placements', '--folds-json', FJ, '--out', OUT + '.unused'] + (['--windows', N[0]] if N else [])
cut = 'if A.record_placements:\n    os.makedirs'; assert t.count(cut) == 1; hook = '# ---------------- pair lock ----------------\n'; assert t.count(hook) == 1; G = dict(__name__='__main__', __file__=p); T0 = time.time()
src = t[:t.index(cut)].replace(hook, hook + "_plant = gen.plant; gen.plant = lambda *a, **k: _plant(*a, **dict(k, zero_amp=True))\n"); exec(compile(src, p, 'exec'), G); D = G['data']; assert G['gen'].STATS['painted'] == G['gen'].STATS['cached'] == 0, 'something was painted'
body = t[t.index('def weights(ds):'):t.index('BOOT_SEGS = sorted(')]; out = dict(doc=__doc__, seconds=time.time() - T0, matching=G['MATCH'], n_crops={}, left={}); FO, GP = G['FJ_FOLD'], G['GROUP']
out['source_fold_equals_window_fold'] = [sum(FO[u] == FO[d['seg']] for d in D if d['kind'] == 'synth' for u in d['_srcs']), sum(len(d['_srcs']) for d in D if d['kind'] == 'synth')]
out['all_planted_letters_same_fold'] = [sum(FO[q['seg']] == G['FOLD'][G['WJ'][x['win']]['seg']] for x in G['PL_REC'] for q in x['sig']['units']), sum(len(x['sig']['units']) for x in G['PL_REC'])]
for run, rows in (('R1 (1 placement per unit)', [d for d in D if d['kind'] != 'synth' or d['k_place'] == 0]), ('twin (K placements)', D)):
    out['n_crops'][run] = {k: {st: sum(d['kind'] == k and d['st'] == st for d in rows) for st in G['BINS']} for k in ('real', 'synth', 'blank')}; out.setdefault('groups_with_crops', {})[run] = {st: {f: len({GP[d['seg']] for d in rows if d['kind'] == 'synth' and d['st'] == st and d['fold'] == f}) for f in (0, 1)} for st in G['BINS']}
    for pu in (False, True):
        E = dict(G, data=rows, A=types.SimpleNamespace(purge_source=pu)); exec(compile(body, p, 'exec'), E)
        for task in ('rs', 'pc'): out['left'][f"{run} | {task} | purge {'on' if pu else 'off'}"] = E['loo_left'](task, E['loo_jobs'](task))
out['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30; json.dump(out, open(OUT, 'w'), indent=1); print('PLAN_OK', json.dumps({k: v for k, v in out.items() if k not in ('doc', 'left')}))
for k, v in out['left'].items():
    for kd in ('real', 'synth'):
        if 'strong' in v[kd]: print(k, '| strong', kd, json.dumps(v[kd]['strong']))
