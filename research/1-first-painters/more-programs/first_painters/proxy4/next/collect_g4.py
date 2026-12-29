"""
"""
import glob, hashlib, json, os, sys; md = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); dry = '--dry' in sys.argv; root, out, filed = [a for a in sys.argv[1:] if a != '--dry']; w = open(filed).read().split(); n = int(w[1]); want = {f'G4__{a}__{c}__s{s}' for c, b in (('0B', 71), ('1B', 81)) for s in range(b, b + n) for a in 'WSBR'}; got, one = {}, set()
for f in sorted(glob.glob(f'{root}/g4-*/out/RESULT_G4.json')):
    o = os.path.dirname(f); Z = json.load(open(f)); pod = o.split('/')[-2]; ok = Z.get('status') == 'OK' and all(v == 0 for v in Z['runs'].values()); bad = [k for k, v in Z.get('out_md5', {}).items() if not os.path.exists(f'{o}/{k}') or md(f'{o}/{k}') != v]; print(pod, Z.get('status'), Z['runs'], 'cores', Z.get('cores'), 'total', Z.get('total_s'), 's, damaged files', bad)
    if not ok: print('   left out: not whole'); continue
    assert not bad, 'REFUSED: damaged files'; names = {k[:-5] for k in Z['out_md5'] if k.startswith('G4__') and k.endswith('.json')}; assert len({x.split('__', 2)[2] for x in names}) == 1 and len(names) == 4, 'REFUSED: not the four arms of one seed'
    for k in names:
        J = json.load(open(f'{o}/{k}.json')); assert k not in got, f'REFUSED: {k} twice'; assert k in want and k == f"G4__{J['arm']}__{J['cell']}__s{J['seed']}" and (dry or J['steps'] == 19200 and not J['dry'] and J['device'] == 'cuda' and '4090' in J['gpu']) and J['weights'] == Z['out_md5'][f'{k}.pt'], f'REFUSED: {k}'; got[k] = o; one.add(json.dumps([J['code'], J['split'], J['torch'], {a: b for a, b in J['precision'].items()}], sort_keys=True))
print(len(got), 'of', len(want), 'runs;', len(one), 'kind of code, split, torch and precision'); miss = sorted(want - set(got))
if miss: print('missing:', miss); sys.exit(4)
assert len(one) == 1, 'REFUSED: pods differ'; os.makedirs(out, exist_ok=True)
for k, o in got.items():
    for e in ('json', 'pt'):
        if not os.path.lexists(f'{out}/{k}.{e}'): os.symlink(os.path.abspath(f'{o}/{k}.{e}'), f'{out}/{k}.{e}')
print('COLLECTED', out)
