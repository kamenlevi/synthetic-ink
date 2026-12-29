"""stock47.py: my own index of the checker's 47 clear stock windows (by md5) -> STOCK47.json. Rebuilt from the pack's manifest; proof: the stock's window numbers land exactly on the 54 filed names. Prints counts only."""
import json, hashlib, numpy as np
md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); F = 'LABS/checks/work/ext2b/LIST_764.tsv'; md(F) == '4572a27d169c8fc6e17faac970e8bbd0' or exit('REFUSED: list md5'); L = 'LABS/'
rd = lambda f: {l.split('\t')[0] for l in open(f).read().splitlines()[1:] if l}; C = rd(F); T = rd(f'{L}/script0211/LIST_4d1.tsv'); M = json.load(open('LABS/first_painters/data/proxy4/grounds/full255/pack/MANIFEST_V5.json'))['windows']; u = np.unique(np.load(f'{L}/diverse_v3/v5/out/DONORS_A.npz')['I'][:, 3]).tolist(); hit = []
for a in (lambda q: True, lambda q: q['fold'] == 0 and q['part'] == 'train', lambda q: q['fold'] != 0 and q['part'] == 'train'):
    for f in (list, sorted): N = f([q['win'] for q in M if a(q)]); max(u) < len(N) and {N[i] for i in u} == T and hit.append([i for i in u if N[i] in C])
assert hit and all(h == hit[0] for h in hit) and len(hit[0]) == 47 and C <= T; json.dump(hit[0], open(f'{L}/loop_r5/STOCK47.json', 'w')); print('47 of', len(u), 'window numbers; equal to lab script0211 STOCK47_INDEX.json:', hit[0] == json.load(open(f'{L}/script0211/STOCK47_INDEX.json')), md(f'{L}/loop_r5/STOCK47.json'))
