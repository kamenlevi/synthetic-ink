"""Reads PLAN3_INCONCLUSIVE.md 3a (the judge (51)): SO against NO, 24 runs of main4so.py, seeds 1-3. read4.py fa4ad618 with this part only: loader, reader and bootstraps are unchanged; no blind step, no extra seeds.

lo / hi = one-sided 97.5 % bounds, lb / ub = one-sided 95 %."""
import io, json, os, sys, zipfile; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, main4so as main4, read3a; px, an = read3a.px, read3a.an; ALL = (0, 1, 2); USE, TARGET = .05, .03
PART = {'SO': (('SO', 'NO'), ('SO', 'NO'), None)}; MORE = {}; TAGS = ['same test letters as A, another question']
def load(d, part, SPf, dry=False):
    arms = PART[part][0]; SP = json.load(open(SPf)); m5 = A.md5f(SPf); R = {}; M = []; assert not [f for f in os.listdir(d) if f.endswith('.tmp')], 'REFUSED: unfinished files'
    for f in sorted(x for x in os.listdir(d) if x.startswith('A3__') and x.endswith('.zip')):
        a = f.split('__')[1]
        if a not in arms: continue
        with zipfile.ZipFile(f'{d}/{f}') as z: r = np.load(io.BytesIO(z.read(f[:-4] + '.npz')))
        m = json.loads(str(r['meta'])); assert f == f"A3__{m['arm']}__{m['cell']}__s{m['seed']}.zip", 'REFUSED: name'; R[m['arm'], m['cell'], 0, m['seed']] = {q: r[q] for q in r.files if q != 'meta'}; M.append(m)
    sd = sorted({k[3] for k in R}); assert sd == [1, 2, 3], f'REFUSED: seeds {sd}'; core = MORE.get(part, arms); want = {(a, c, 0, s) for a in arms for c in A.CELLS for s in sd if s <= 3 or a in core}; assert set(R) == want, f'REFUSED: missing {len(want - set(R))}, extra {len(set(R) - want)} runs'
    for q in ('code', 'steps', 'split', 'net'): assert len({json.dumps(m[q], sort_keys=True) for m in M}) == 1, f'REFUSED: runs differ in {q}'
    assert M[0]['split'] == m5 and (dry or not any(m['dry'] for m in M) and M[0]['steps'] == 19200 and M[0]['code'] == main4.code()), 'REFUSED: smoke runs, another split, or not the filed code'
    for c in A.CELLS: assert len({m['ink'] for m in M if m['cell'] == c and m['ink']}) <= 1, 'REFUSED: painted crops differ within a cell'; assert len({tuple(map(str, r['wins'])) for k, r in R.items() if k[1] == c}) == 1 and set(map(str, R[arms[0], c, 0, 1]['wins'])) <= set(SP['cells'][c]['test']), 'REFUSED: other test windows'
    return SP, R, M
def reader(SP, R, arms, seeds, cells=A.CELLS, keep=None, seeds_fixed=False):
    """keep(window) -> bool: report-only subsets. One draw of seeds serves every arm"""
    Q = {}
    for k, r in R.items():
        if k[0] not in arms or k[1] not in cells or k[3] not in seeds: continue
        if keep is not None: ok = np.array([keep(str(w)) for w in r['wins']], bool)[r['u_win']]; r = {q: (v[ok] if q.startswith('u_') else v) for q, v in r.items()}
        Q[k] = r
    read3a.patch(SP['comp']); [an.tab(Q, k[0], 0, k[3], [k[1]], 'u_auc') for k in Q]; E = an.Read(dict(cells=dict.fromkeys(cells)), Q); assert E.A == [0]
    if seeds_fixed: E.ix = {0: np.tile(np.arange(E.k), (an.NB, 1))}
    return E
def verdict(part, T):
    g, so = T['main'], T['level_so']
    if g['lo'] > 0 and so['lo'] > 0: return "PAINTED INK TEACHES REAL INK, SCRAMBLED INK DOESN'T DO AS WELL"
    if g['lo'] <= 0 and 2.49 * g['se'] <= USE and g['ub'] < USE: return 'NO CUE SEEN BEYOND SCRAMBLED INK' + ('' if so['lo'] > 0 else ': painted ink alone taught no reading of real ink at this scale')
    return 'INCONCLUSIVE'
def contrasts(E, part, b=ALL):
    g = lambda a: E.gain(a, 0, b); arms, (x, y), nul = PART[part]; T = dict(main=E.ci(g(x) - g(y)))
    if nul: T['null'] = E.ci(g(x) - g(nul)); T['null_vs_base'] = E.ci(g(nul) - g(y))
    return T
def read(part, d, SPf, OUT=None, dry=False, out=print, samples=None):
    SP, R, M = load(d, part, SPf, dry); arms, (x, y), nul = PART[part]; seeds = tuple(sorted({k[3] for k in R})); three = (1, 2, 3); E = reader(SP, R, MORE.get(part, arms), seeds); T = contrasts(E if part != 'B1N' else reader(SP, R, arms, three), part)
    T |= {f'level_{a.lower()}': E.ci(E.gain(a, 0, ALL)) for a in arms}
    v = verdict(part, T); f = lambda q: f"{q['v']:+.3f}, 97.5 % bounds [{q['lo']:+.3f}, {q['hi']:+.3f}], SE {q['se']:.4f}"; nm = dict(main=f'{x} - {y}', null=f'{x} - {nul}', null_vs_base=f'{nul} - {y}', level_so='SO over chance', level_no='NO over chance'); out(f"A3 PLAN 3, 3a: {len(R)} runs, seeds {list(seeds)}, GPUs {sorted({m['device'] for m in M})}"); [out(f'   {nm[k]}: {f(q)}') for k, q in T.items()]; out(f'VERDICT: {v}'); tags = sorted({t for m in M for t in m['tags']} | set(TAGS)); [out(f'   TAG: {t}') for t in tags]; S = {}
    def sub(name, fn):
        try: S[name] = {k: {a: float(q[a]) for a in ('v', 'lo', 'hi', 'se')} for k, q in fn().items()}; out(f'   report-only, {name}: ' + '; '.join(f"{nm[k]} {q['v']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]" for k, q in S[name].items()))
        except (AssertionError, ZeroDivisionError, ValueError, IndexError, KeyError): S[name] = None; out(f'   report-only, {name}: too few letters')
    core = [a for a in arms if a in MORE.get(part, arms)] if part != 'B1N' else list(arms); seeds = three if part == 'B1N' else seeds; E = reader(SP, R, core, seeds) if part == 'B1N' else E; [sub(px.BINS[b], lambda: contrasts(E, part, (b,))) for b in ALL]; sc = samples or {w: w['sample'] for w in ()}
    for s in sorted(set((samples or {}).values())): sub(s, lambda: contrasts(reader(SP, R, core, seeds, keep=lambda w: samples[w] == s), part))
    for fo in '01': sub(f'fold {fo}', lambda: contrasts(reader(SP, R, core, seeds, [c for c in A.CELLS if c[0] == fo]), part))
    for c in A.CELLS: sub(f'cell {c}', lambda: contrasts(reader(SP, R, core, seeds, [c]), part))
    for s in seeds: g = {a: E.gain(a, 0, ALL)[seeds.index(s)] for a in core}; out(f'   seed {s}: {x} - {y} {g[x] - g[y]:+.3f}')
    if OUT: cl = lambda o: {k: cl(q) for k, q in o.items()} if isinstance(o, dict) else float(o) if isinstance(o, (np.floating, float)) else o; json.dump(dict(part=part, verdict=v, main=cl(T), report_only=S, tags=tags, seeds=list(seeds), code=dict(read4so=A.md5f(os.path.abspath(__file__)), **M[0]['code']), sealed={f: A.md5f(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.startswith('A3__') and f.endswith('.zip')}), open(OUT, 'x'), indent=1)
    return v, T
if __name__ == '__main__':
    a = sys.argv; SM = {w['win']: w['sample'] for w in json.load(open(f'{A.S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']} if a[1] == 'read' else None
    assert a[1:3] == ['read', 'SO'] and not os.path.exists(a[5]), 'REFUSED: read once'; read(a[2], a[3], a[4], a[5], samples=SM)
