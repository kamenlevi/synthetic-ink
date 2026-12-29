"""the painter lab route B prep (the lead 09:03, (228) sec. 2): reader-free letter / place count for cell 0A's test side with read_mix.letters (cd485b4b, unchanged; CELL set to '0A' from outside), and each place's pairing with 0A's real pool (ITEMS3_0A outline windows) by MANIFEST seg. Labels only, no reader, no score."""
import sys, json, collections; import numpy as np
N = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, N); import read_mix as R
assert R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb'
S = 'LABS/first_painters/data'; T9 = 'DISK/prizes_renders/the painter lab/a3main'; out = {}
for c in ('0B', '0A'):
    R.CELL = c; P, L, C = R.letters(f'{S}/cgen5/pack', f'{S}/a3speed/kit_real_v3/SPLIT3.json', 'LABS/tiny/TINY_SHARES.json', False)
    M = {w['win']: w for w in json.load(open(f'{S}/cgen5/pack/MANIFEST_V5.json'))['windows']}; A = json.load(open(f'{T9}/kit_{c}/A3_MANIFEST_V5.json'))['windows']
    src = sorted(set(map(int, np.load(f'{T9}/ink_{c}/ITEMS3_{c}.npz', allow_pickle=False)['items'][:, 3]))); sseg = {M[A[i]['win']]['seg'] for i in src}
    cs = collections.defaultdict(set); [cs[w['comp']].add(w['seg']) for w in M.values()]
    pl = collections.defaultdict(lambda: [None, 0])
    for e in L: pl[e['place']][0] = str(e['scroll']); pl[e['place']][1] += 1
    t = collections.Counter(); n = collections.Counter()
    for p, (sc, k) in pl.items(): key = f'{sc} {"paired" if cs[p] & sseg else "unpaired"}'; t[key] += 1; n[key] += k
    out[c] = dict(counts=C, src_windows=len(src), src_by_scroll=dict(collections.Counter(A[i]['sample'] for i in src)), places=dict(t), letters=dict(n), letters_total=len(L), decided=sum(v for k, v in n.items() if not k.startswith('PHerc0814')), decided_places=sum(v for k, v in t.items() if not k.startswith('PHerc0814')))
    print(c, json.dumps(out[c]), flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1); print('WROTE', sys.argv[1])
