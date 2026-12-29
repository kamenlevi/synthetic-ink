"""DRY mechanics: the crops obs_v5d and obs_twin_v5d build (their own source, stopped before any statistic) on the dry dev3 windows. Dumps one md5 per crop.
"""
import sys, json, hashlib, os
S = 'LABS/first_painters/'; f, cfg, out = sys.argv[1:4]; c = json.load(open(cfg)); p = f'{S}/code/{f}'; t = open(p).read(); cut = 'COUNTS = {k: {st: sum('; assert t.count(cut) == 1
sys.argv = [p, '--d1root', f'{S}/data/d1merged', '--split-tag', 'the painter lab-PC-dev3', '--bank', c['bank'], '--sig', c['sig'], '--config', cfg, '--gen', f'{S}/code/cgen4/gen_cgen4.py', '--real-index', f"{c['bank']}/INDEX.json", '--blank-v2', '--dry', '--out', out + '.unused']
G = dict(__name__='__main__', __file__=p); exec(compile(t[:t.index(cut)], p, 'exec'), G); m = lambda a: hashlib.md5(a.tobytes()).hexdigest()
json.dump(dict(dry='NOT A RESULT', rows=[dict(kind=d['kind'], uid=d['uid'], ci=int(d['ci']), cy=d['_cy'], cx=d['_cx'], st=d['st'], src=d.get('src'), try_=d.get('try_'), k=d.get('k_place'), md5=m(d['x']), mask=m(d['_mask']), a3=m(d['_a3'])) for d in G['data']],
               rej=G['REJ'], match=G['MATCH'], gen=G['gen'].STATS, tim=G['TIM'], windows=G['names']), open(out, 'w'), indent=1); print(f, 'crops', len(G['data']), G['MATCH'], G['gen'].STATS)
