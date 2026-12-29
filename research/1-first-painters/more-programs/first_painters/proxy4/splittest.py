""""""
import sys; p = 'LABS/first_painters/code/proxy4/gate_v2r.py'; OUT, KS = sys.argv[1], sys.argv[2].split(','); t = open(p).read(); a = '    for kind, w in want.items():\n'; assert t.count(a) == 1; t = t.replace(a, f'    for kind, w in ((k, v) for k, v in want.items() if k in {KS!r}):\n'); sys.argv = [p, 'test', OUT]; exec(compile(t, p, 'exec'), {'__name__': '__main__', '__file__': p})
