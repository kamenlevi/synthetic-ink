"""lab halo: compact per-cell lines (filed word + report-only controls) from HALO_ANALYSIS.json (+ HALO_FOLLOW.json, MASKX json if given) -> stdout + RESULT_LINES.json
"""
import hashlib, json, sys
A = json.load(open(sys.argv[1])); F = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None; X = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
g = lambda z: f'{z[0]:+.3f} [{z[1]:+.3f}, {z[2]:+.3f}]'; out = {}
for c in ('0B', '1A', '1B'):
    if c not in A['cells']: continue
    C = A['cells'][c]; o = C['lines']['halo 2-8 | all']; m = o.get('msm', {}); out[c] = dict(word=o['word'], n=o['n'], places=o['places'], no_moved_place=o['dropped'], spread_REAL=o['excess_REAL'], spread_MOVED=o['excess_MOVED'], spread_RANDOM=o['excess_RANDOM'], delta=o['delta'], s_ink=o['s_ink'], f=o['f'], sd=dict(REAL=o['sd_REAL'][0], BLANK=o['sd_BLANK'][0], MOVED=o['sd_MOVED'][0], RANDOM=o['sd_RANDOM'][0]), msm=m, by_window=C['halo_by_window']['delta'], scrolls={k.split(' | ')[1]: dict(word=v.get('word'), n=v['n'], delta=v.get('delta'), spread_REAL=v.get('excess_REAL'), spread_MOVED=v.get('excess_MOVED')) for k, v in C['lines'].items() if k.startswith('halo 2-8 | PHerc')})
    print(f"{c}: FILED WORD {o['word']} | n {o['n']} letters on {o['places']} places ({o['dropped']} without a bare place) | halo 2-8 spread beyond bare host papyrus: REAL {g(o['excess_REAL'])}, MOVED {g(o['excess_MOVED'])}, RANDOM {g(o['excess_RANDOM'])} | Delta {g(o['delta'])}, s_ink {g(o['s_ink'])} | windows redrawn: Delta {g(C['halo_by_window']['delta'])}")
    if m: print(f"     report-only SAME PIXELS (MSM): spread {g(m['excess_MSM'])} vs REAL {g(m['excess_REAL'])}; s_ink {g(m['s_ink'])}")
    for k, v in out[c]['scrolls'].items(): print(f"     report-only {k}: n {v['n']}" + (f", REAL {g(v['spread_REAL'])}, MOVED {g(v['spread_MOVED'])}, Delta {g(v['delta'])}, word {v['word']}" if v.get('delta') else ''))
    if F and c in F['cells'] and 'F7' in F['cells'][c]: q = F['cells'][c]['F7']; print(f"     report-only POST HOC same pixels >= 90 %: n {q['n']}, REAL {g(q['excess_REAL'])}, MSM90 {g(q['excess_MSM90'])}, Delta {g(q['delta'])}"); out[c]['F7'] = q
    if X and c in X['cells']: q = X['cells'][c]; out[c]['maskx'] = q; print(f"     report-only EXACT MASK (MASKX): " + '; '.join(f"{k} n {v['n']}: spread {g(v['excess_X'])} vs REAL {g(v['excess_REAL'])}, Delta {g(v['delta'])}" for k, v in q.items() if isinstance(v, dict) and 'delta' in v))
json.dump(dict(analysis=hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest(), cells=out), open(sys.argv[2], 'w'), indent=1)
