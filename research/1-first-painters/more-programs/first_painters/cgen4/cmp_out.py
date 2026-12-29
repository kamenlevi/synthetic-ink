""""""
import sys, json, os
def walk(a, b, p=''):
    if type(a) is dict and type(b) is dict:
        for k in sorted(set(a) | set(b)): yield from walk(a.get(k, '<absent>'), b.get(k, '<absent>'), f'{p}/{k}')
    elif a != b and not (a != a and b != b): yield p
A, B = (json.load(open(p)) for p in sys.argv[1:3]); L = list(walk(A, B)); print('paths that differ:', L)
s = [p[:-5] + '.percrop_cues.json' for p in sys.argv[1:3]]
if all(map(os.path.exists, s)): x, y = (json.load(open(q)) for q in s); print('per-crop sidecar identical:', x == y, len(x['rows']), 'rows; crop bytes md5 equal:', x['crop_bytes_md5'] == y['crop_bytes_md5'])
