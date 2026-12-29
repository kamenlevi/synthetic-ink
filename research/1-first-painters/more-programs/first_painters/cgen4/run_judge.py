""""""
import sys, json; p = sys.argv[1]; sys.argv = sys.argv[1:]; G = dict(__name__='__main__', __file__=p)
try: exec(compile(open(p).read(), p, 'exec'), G)
finally:
    if G.get('gen') is not None: s = G['gen'].STATS; json.dump(s, open(sys.argv[sys.argv.index('--out') + 1] + '.gen_stats.json', 'w')); print('GEN_STATS', s, flush=True)
