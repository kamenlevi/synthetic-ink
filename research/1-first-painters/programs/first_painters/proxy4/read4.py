"""Reads A3's main comparison, step 1 (the judge (44): A, then B as frozen). Rules: A3_V3_ADDENDUM2.md 3-4 with the judge's answers; filed in A3_STEP1_FROZEN.md before any run.

       read4.py read PART RUNS_DIR SPLIT3.json OUT.json      the one read
PART = A (R, R25, S25, N25) | B1 (ADD, R2; + ADDN in B1N) | B2 (S, N; with A's R). Score: the scorer's per-letter AUC minus its measured chance, bins mixed .45 / .35 / .20, all four test halves pooled; 4,000 paired bootstraps over surface components and seeds (analyze.py efe72f1f, component tables of read3a.py).
lo / hi = one-sided 97.5 % bounds, lb / ub = one-sided 95 %. MDE = 2.80 x SE (97.5 %), 2.49 x SE (95 %)."""
import io, json, os, sys, zipfile; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, main4, read3a; px, an = read3a.px, read3a.an; ALL = (0, 1, 2); USE, TARGET = .05, .03
PART = {'A': (('R', 'R25', 'S25', 'N25'), ('S25', 'R25'), 'N25'), 'B1': (('ADD', 'R2'), ('ADD', 'R2'), None), 'B1N': (('ADD', 'R2', 'ADDN'), ('ADD', 'R2'), 'ADDN'), 'B2': (('R', 'S', 'N'), ('S', 'R'), 'N')}; MORE = {'A': ('R25', 'S25', 'N25'), 'B1': ('ADD', 'R2'), 'B1N': ('ADD', 'R2')}      # arms that may have seeds 4-5
def switch(p):
    """"""
    J = json.load(open(p)); assert J.get('extra_seeds') in ('funded', 'dropped') and J.get('by') and J.get('at'), 'REFUSED: no decision on the extra seeds'; return J['extra_seeds'] == 'funded'
def load(d, part, SPf, dry=False):
    arms = PART[part][0]; SP = json.load(open(SPf)); m5 = A.md5f(SPf); R = {}; M = []; assert not [f for f in os.listdir(d) if f.endswith('.tmp')], 'REFUSED: unfinished files'
    for f in sorted(x for x in os.listdir(d) if x.startswith('A3__') and x.endswith('.zip')):
        a = f.split('__')[1]
        if a not in arms: continue
        with zipfile.ZipFile(f'{d}/{f}') as z: r = np.load(io.BytesIO(z.read(f[:-4] + '.npz')))
        m = json.loads(str(r['meta'])); assert f == f"A3__{m['arm']}__{m['cell']}__s{m['seed']}.zip", 'REFUSED: name'; R[m['arm'], m['cell'], 0, m['seed']] = {q: r[q] for q in r.files if q != 'meta'}; M.append(m)
    sd = sorted({k[3] for k in R}); assert sd in ([1, 2, 3], [1, 2, 3, 4, 5]), f'REFUSED: seeds {sd}'; core = MORE.get(part, arms); want = {(a, c, 0, s) for a in arms for c in A.CELLS for s in sd if s <= 3 or a in core}; assert set(R) == want, f'REFUSED: missing {len(want - set(R))}, extra {len(set(R) - want)} runs'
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
def noise(SP, R, pair, seeds):
    """blind: variance = components + seeds / k. The component part is the bootstrap variance with the seeds held fixed -> SE now and SE predicted with 5 seeds"""
    v = [(lambda E: E.ci(E.gain(pair[0], 0, ALL) - E.gain(pair[1], 0, ALL))['se'] ** 2)(reader(SP, R, pair, seeds, seeds_fixed=f)) for f in (False, True)]; k = len(seeds); c = min(v[1], v[0]); return dict(se=v[0] ** .5, mde975=2.8 * v[0] ** .5, mde95=2.49 * v[0] ** .5, se_components=c ** .5, mde975_at_5=2.8 * (c + (v[0] - c) * k / 5) ** .5)
def blind(part, d, SPf, sw, dry=False, out=print):
    assert part in ('A', 'B1') and switch(sw), 'REFUSED: the extra seeds were dropped before the first run; no standard error is printed ahead of the read'; SP, R, M = load(d, part, SPf, dry); pair = PART[part][1]; assert len({k[3] for k in R}) == 3; q = noise(SP, R, pair, (1, 2, 3)); add = q['mde975'] > TARGET and q['mde975_at_5'] <= TARGET; out(f"BLIND CHECK {part}, {pair[0]} - {pair[1]}: " + ', '.join(f'{k} {v:.4f}' for k, v in q.items()) + f" | target {TARGET} -> {'ADD seeds 4-5 for ' + ', '.join(MORE[part]) if add else 'no more seeds'}"); return add
def verdict(part, T):
    g, n = T['main'], T.get('null'); helps = g['lo'] > 0
    if part == 'A':
        if helps and n['lo'] > 0: return 'HELPS WHEN REAL INK IS SCARCE'
        if helps: return 'INCONCLUSIVE: better than scarce real ink alone, but not shown to be the ink: scrambled ink may do as well'
        sees = T['level']['lb'] > .05 and T['more_real']['lb'] > 0 and 2.49 * g['se'] <= USE
        if sees and g['ub'] < 0: return 'HARMS AT THIS SCALE (scarce test); triggers the larger test, no verdict on synthetic ink'
        if sees and g['ub'] < USE: return 'NO GAIN SEEN YET (scarce test); triggers the larger test, no verdict on synthetic ink'
        return 'INCONCLUSIVE' + ('' if sees else ': this ground could not have shown a gain of .05 reliably')
    if part == 'B1': return 'ADD - R2 > 0: run the control ADDN before any claim' if helps else 'INCONCLUSIVE or no gain as an addition: see the bounds' if g['ub'] >= USE else 'NO GAIN OF .05 SEEN AS AN ADDITION'
    if part == 'B1N': return 'HELPS AS AN ADDITION' if helps and n['lo'] > 0 else 'INCONCLUSIVE: a gain over R2, but not shown to be the ink' if helps else 'INCONCLUSIVE'
    return 'SECONDARY, makes no verdict of its own'
def contrasts(E, part, b=ALL):
    g = lambda a: E.gain(a, 0, b); arms, (x, y), nul = PART[part]; T = dict(main=E.ci(g(x) - g(y)))
    if nul: T['null'] = E.ci(g(x) - g(nul)); T['null_vs_base'] = E.ci(g(nul) - g(y))
    return T
def read(part, d, SPf, OUT=None, dry=False, out=print, samples=None):
    SP, R, M = load(d, part, SPf, dry); arms, (x, y), nul = PART[part]; seeds = tuple(sorted({k[3] for k in R})); three = (1, 2, 3); E = reader(SP, R, MORE.get(part, arms), seeds); T = contrasts(E if part != 'B1N' else reader(SP, R, arms, three), part)
    if part == 'B1N': T['main'] = E.ci(E.gain(x, 0, ALL) - E.gain(y, 0, ALL))                      # ADD - R2 as in B1, with all its seeds; ADD - ADDN on seeds 1-3, which all three arms have
    if part == 'A': E3 = reader(SP, R, ('R', 'R25'), three); T |= dict(level=E3.ci(E3.gain('R', 0, ALL)), more_real=E3.ci(E3.gain('R', 0, ALL) - E3.gain('R25', 0, ALL)))
    v = verdict(part, T); f = lambda q: f"{q['v']:+.3f}, 97.5 % bounds [{q['lo']:+.3f}, {q['hi']:+.3f}], SE {q['se']:.4f}"; nm = dict(main=f'{x} - {y}', null=f'{x} - {nul}', null_vs_base=f'{nul} - {y}', level='R over chance', more_real='R - R25'); out(f"A3 STEP 1, PART {part}: {len(R)} runs, seeds {list(seeds)}, GPUs {sorted({m['device'] for m in M})}"); [out(f'   {nm[k]}: {f(q)}') for k, q in T.items()]; out(f'VERDICT: {v}'); tags = sorted({t for m in M for t in m['tags']}); [out(f'   TAG: {t}') for t in tags]; S = {}
    def sub(name, fn):
        try: S[name] = {k: {a: float(q[a]) for a in ('v', 'lo', 'hi', 'se')} for k, q in fn().items()}; out(f'   report-only, {name}: ' + '; '.join(f"{nm[k]} {q['v']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]" for k, q in S[name].items()))
        except (AssertionError, ZeroDivisionError, ValueError, IndexError, KeyError): S[name] = None; out(f'   report-only, {name}: too few letters')
    core = [a for a in arms if a in MORE.get(part, arms)] if part != 'B1N' else list(arms); seeds = three if part == 'B1N' else seeds; E = reader(SP, R, core, seeds) if part == 'B1N' else E; [sub(px.BINS[b], lambda: contrasts(E, part, (b,))) for b in ALL]; sc = samples or {w: w['sample'] for w in ()}
    for s in sorted(set((samples or {}).values())): sub(s, lambda: contrasts(reader(SP, R, core, seeds, keep=lambda w: samples[w] == s), part))
    for fo in '01': sub(f'fold {fo}', lambda: contrasts(reader(SP, R, core, seeds, [c for c in A.CELLS if c[0] == fo]), part))
    for c in A.CELLS: sub(f'cell {c}', lambda: contrasts(reader(SP, R, core, seeds, [c]), part))
    for s in seeds: g = {a: E.gain(a, 0, ALL)[seeds.index(s)] for a in core}; out(f'   seed {s}: {x} - {y} {g[x] - g[y]:+.3f}')
    if OUT: cl = lambda o: {k: cl(q) for k, q in o.items()} if isinstance(o, dict) else float(o) if isinstance(o, (np.floating, float)) else o; json.dump(dict(part=part, verdict=v, main=cl(T), report_only=S, tags=tags, seeds=list(seeds), code=dict(read4=A.md5f(os.path.abspath(__file__)), **M[0]['code']), sealed={f: A.md5f(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.startswith('A3__') and f.endswith('.zip')}), open(OUT, 'x'), indent=1)
    return v, T
if __name__ == '__main__':
    a = sys.argv; SM = {w['win']: w['sample'] for w in json.load(open(f'{A.S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']} if a[1] == 'read' else None
    if a[1] == 'blind': blind(*a[2:6])
    else: assert a[1] == 'read' and not os.path.exists(a[5]), 'REFUSED: read once'; read(a[2], a[3], a[4], a[5], samples=SM)
