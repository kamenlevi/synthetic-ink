"""lab variety: the checker's proof that the bands code is unchanged: the filed BANDS_VARIETY.json (fd4d65ed) vs a rebuild by the current variety.py into scratch; every key equal except _meta.code / _meta.when"""
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3]); ma, mb = a.pop('_meta'), b.pop('_meta')
eq = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True); md = {k: (ma[k], mb[k]) for k in ma if ma[k] != mb.get(k)}
print('rows / diversity / controls / cross EQUAL:', eq, '| _meta differences:', md); sys.exit(0 if eq and set(md) <= {'code', 'when'} else 1)
