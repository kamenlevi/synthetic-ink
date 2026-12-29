"""the painter lab route B ((231) 2b (ii)): the letter ID lists of both cells' test sides, from read_mix.letters (cd485b4b, CELL set from outside), labels only, no reader, no score.
ID of a letter = [window name, its position in the window (own), place (MANIFEST comp), scroll], in letters() order. Writes LETTERS_ROUTEB.json; counts must equal ROUTEB_COUNT d7cf140b."""
import sys, json, collections; N = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, N); import read_mix as R
assert R.md5(R.__file__) == 'cd485b4b9b53474a4087fa1fd618e2bb'; S = 'LABS/first_painters/data'; C0 = json.load(open(f'{S}/teach/routeb/ROUTEB_COUNT.json')); out = {}
for c in ('0B', '0A'):
    R.CELL = c; P, L, C = R.letters(f'{S}/cgen5/pack', f'{S}/a3speed/kit_real_v3/SPLIT3.json', 'LABS/tiny/TINY_SHARES.json', False); assert C == C0[c]['counts'], c
    ids = [[str(e['n']), [int(v) for v in e['own']], str(e['place']), str(e['scroll'])] for e in L]; assert all(P.names[e['w']] == e['n'] for e in L); t = collections.Counter(i[3] for i in ids); p = {s: len({i[2] for i in ids if i[3] == s}) for s in t}
    out[c] = dict(ids=ids, letters_by_scroll=dict(t), places_by_scroll=p); print(c, dict(t), p, flush=True)
json.dump(out, open(sys.argv[1], 'w')); print('WROTE', sys.argv[1])
