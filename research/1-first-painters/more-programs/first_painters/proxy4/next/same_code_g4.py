""""""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gate4 as g
a, b = g.code(), json.load(open(sys.argv[1]))['code']; d = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]; print(len(a), 'files here,', len(b), 'in the record; different:', d or 'none'); sys.exit(1 if d else 0)
