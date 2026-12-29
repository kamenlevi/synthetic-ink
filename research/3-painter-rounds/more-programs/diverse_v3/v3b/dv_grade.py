"""lab diverse dv_grade.py: check (d) of (281) 3 and the R-N rule (PF0_DIVERSE 3, A1 2). Grades the painted letters of a VIEWS file (dv_measure.py: arms U = Round 2, D = diverse, same build)
with lab variety's checker: variety.py's ROWS extractors, gstat / boot / word / diversity / canon, imported UNCHANGED from the version its CHECKED file names (md5 asserted, --variety-md5), and its
BANDS_VARIETY.json for the side's TRAINING half only (side A -> P4B, side B -> P4A). lab variety's controls decide gradability ('checker cannot grade' never reads RED).
  clean / axial / share rows: the painted graded statistic (W90, axial SD, share) vs real's 99 % band -> GREEN / RED / MATERIAL (variety.word).
  noisy rows: real per-letter spread is not measurable on either half, so the R-N bound applies: bound = max(real hi, U's painted SD); D within bound -> 'WITHIN R-N', else 'ABOVE R-N'.
  diversity: near-copy share, NN median, distinct (400-letter subsamples), per arm, vs real's band; pairwise distance median / 5 / 95 % beside.
"""
import os, sys, json, argparse, hashlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
LB = 'LABS/'; HERE = f'{LB}/diverse_v3/v3b'; OUT = f'{HERE}/out'
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
import numpy as np
HALF = {'A': 'P4B', 'B': 'P4A'}
def main():
    p = argparse.ArgumentParser(); p.add_argument('side', choices=['A', 'B']); p.add_argument('views'); p.add_argument('tag'); p.add_argument('--variety-md5', required=True); a = p.parse_args()
    out = f'{OUT}/GRADE_{a.tag}'; os.path.exists(out + '.json') and sys.exit(f'{out}.json exists: one reading')
    vf = f'{LB}/variety/variety.py'; md5f(vf) == a.variety_md5 or sys.exit(f'REFUSED: variety.py is not {a.variety_md5}'); sys.path.insert(0, f'{LB}/variety'); import variety as VA
    md5f(VA.__file__) == a.variety_md5 or sys.exit('REFUSED: imported variety differs')
    B = json.load(open(VA.BANDS)); h = HALF[a.side]; V, CL, dfs, cov = [], [], set(), []
    for vf_ in a.views.split(','):
        J = json.load(open(vf_)); J['side'] == a.side or sys.exit('REFUSED: views are for the other side'); V += J['views']; CL.append(np.load(vf_[:-5] + '_canon.npy')); dfs.add(J['dials_file']); cov += list(range(J['k0'], J['k1']))
    len(dfs) == 1 or sys.exit('REFUSED: shards drawn with different dials'); len(cov) == len(set(cov)) or sys.exit('REFUSED: shards overlap'); Cn = np.concatenate(CL)
    len(Cn) == len(V) or sys.exit('canon rows'); arm = np.array([v['arm'] for v in V]); T = dict(rows=[], diversity=[], meta={}); L = []
    for name, kind, pap, ext, pex in VA.ROWS:
        b = B['rows'][h][name]; ctl = B['controls'][h][name]; vals = {}
        for ar in ('U', 'D'):
            sel = [v for v, m in zip(V, arm == ar) if m]
            if not sel: continue
            x = np.array([pex(v) for v in sel], float); vals[ar] = (VA.gstat(kind, x, None), VA.beside(kind, x))
        for ar, (pv, bs) in vals.items():
            if kind == 'noisy':
                bound = max(b['hi'], vals['U'][0]) if 'U' in vals else b['hi']; w = ('WITHIN R-N' if pv <= bound else 'ABOVE R-N') if ar == 'D' else ('within real hi' if pv <= b['hi'] else 'above real hi')
                if b['hi'] == 0 and ar == 'D' and 'U' in vals: bound = 1.05 * vals['U'][0]; w = 'ZERO-WIDTH: WITHIN 1.05x U' if pv <= bound else 'ZERO-WIDTH: ABOVE 1.05x U'      # (281g) 3
            else:
                w = VA.word(pv, b)
                if not ctl['gradable']: w = f'checker cannot grade ({w})'
                bound = None
            T['rows'].append(dict(row=name, kind=kind, arm=ar, half=h, paint=pv, real=b['v'], lo=b['lo'], hi=b['hi'], M=b['M'], bound=bound, word=w, paint_beside=bs, real_beside=b['beside']))
            L.append(f'{name:42s} {ar} {h} paint {pv:9.4f}  real {b["v"]:9.4f} [{b["lo"]:.4f}, {b["hi"]:.4f}]' + (f' bound {bound:.4f}' if bound is not None else '') + f'  {w}')
    for ar in ('U', 'D'):
        q = np.flatnonzero(arm == ar)
        if not len(q): continue
        hs = [V[j]['_hash'] for j in q]; uh = {}; ids = np.array([uh.setdefault(x, len(uh)) for x in hs]); U = np.stack([Cn[q[np.flatnonzero(ids == u)[0]]] for u in range(len(uh))]); dvs = VA.diversity(U, ids)
        for st in ('near_copy', 'nn_median', 'distinct'):
            b = B['diversity'][h][st]; ctl = B['controls'][h][f'diversity {st}']; pv = float(np.median(dvs[st])); w = VA.word(pv, b) if ctl['gradable'] else f'checker cannot grade ({VA.word(pv, b)})'
            T['diversity'].append(dict(stat=st, arm=ar, half=h, paint=pv, paint_lo=float(np.percentile(dvs[st], 2.5)), paint_hi=float(np.percentile(dvs[st], 97.5)), real=b['v'], lo=b['lo'], hi=b['hi'], word=w))
            L.append(f'diversity {st:12s} {ar} {h} paint {pv:.4f} [{np.percentile(dvs[st], 2.5):.4f}, {np.percentile(dvs[st], 97.5):.4f}]  real {b["v"]:.4f} [{b["lo"]:.4f}, {b["hi"]:.4f}]  {w}')
        T['meta'][ar] = dict(letters=len(q), distinct_outlines=len(uh), distinct_items=len({V[j]['item'] for j in q}), distinct_hosts=len({V[j]['host'] for j in q}), unpainted_s4=int(sum(V[j]['s4'] < 0 for j in q)),
                             pairs=dict(median=dvs['pair_median'], p5=dvs['pair_p5'], p95=dvs['pair_p95']))
        L.append(f'meta {ar}: {T["meta"][ar]}')
    # (281b) confirmation: the 7 geometry rows of the shape pick, arm D, must show no MATERIAL row (variety.word); beside, real P4A vs P4B bands and the reverse
    GEO7 = ['K area (px)', 'K box h (px)', 'K box w (px)', 'stroke width (px)', 'orientation (axial circular SD, deg)', 'near_copy', 'nn_median']; o = {'P4A': 'P4B', 'P4B': 'P4A'}[h]; G = []
    for g in GEO7:
        r = [x for x in (T['rows'] if g in B['rows'][h] else T['diversity']) if (x.get('row') or x.get('stat')) == g and x['arm'] == 'D']
        if not r: continue
        r = r[0]; bo = (B['rows'][o] if g in B['rows'][o] else B['diversity'][o])[g]; bh = (B['rows'][h] if g in B['rows'][h] else B['diversity'][h])[g]
        G.append(dict(row=g, paint=r['paint'], word=r['word'], band=[r['lo'], r['hi']], M=bh['M'], real_other_half=bo['v'], word_other_vs_this=VA.word(bo['v'], bh), word_this_vs_other=VA.word(bh['v'], bo)))
        L.append(f'GEO7 {g:40s} D {r["paint"]:9.4f} [{r["lo"]:.4f}, {r["hi"]:.4f}] {r["word"]:9s} | real {o} {bo["v"]:.4f} vs {h} band: {G[-1]["word_other_vs_this"]}; real {h} {bh["v"]:.4f} vs {o} band: {G[-1]["word_this_vs_other"]}')
    if G:
        nm = [x['row'] for x in G if 'MATERIAL' in x['word']]; ing = sum(x['word'] == 'GREEN' for x in G)
        T['geo7'] = dict(rows=G, material=nm, green=ing, confirm=(not nm) and len(G) == 7); L.append(f'GEO7 (281b) confirmation: {"HOLDS" if T["geo7"]["confirm"] else "FAILS"}; MATERIAL rows {nm}; inside the band on {ing} of {len(G)}')
    # (283) medians beside: painted vs real p50 of area, stroke width, box h / w, per arm; the level word = variety's boot (places, 4 000 draws, seed 59, 99 %) and word() applied to the MEDIAN
    R = VA.load_real()[h]; pl = np.array([x['place'] for x in R]); T['medians'] = []
    for name, kind, pap, ext, pex in VA.ROWS:
        if name not in GEO7[:4]: continue
        x, _ = VA.rowdata(R, ext); g_, gi = np.unique(pl, return_inverse=True); idx = [np.flatnonzero(gi == i) for i in range(len(g_))]; rng = np.random.default_rng(VA.BSEED)
        S = np.array([np.nanmedian(x[np.concatenate([idx[i] for i in rng.integers(0, len(g_), len(g_))])]) for _ in range(VA.NB)]); bm = dict(v=float(np.nanmedian(x)), lo=float(np.percentile(S, .5)), hi=float(np.percentile(S, 99.5))); bm['M'] = .5 * (bm['hi'] - bm['lo'])
        for ar in ('U', 'D'):
            sel = [v for v, m in zip(V, arm == ar) if m]
            if not sel: continue
            pm = float(np.nanmedian(np.array([pex(v) for v in sel], float))); w = VA.word(pm, bm)
            T['medians'].append(dict(row=name, arm=ar, half=h, paint_p50=pm, real_p50=bm['v'], lo=bm['lo'], hi=bm['hi'], M=bm['M'], ratio=pm / bm['v'], level_word=w))
            L.append(f'MEDIAN {name:22s} {ar} paint {pm:9.2f}  real {h} {bm["v"]:9.2f} [{bm["lo"]:.2f}, {bm["hi"]:.2f}]  x{pm / bm["v"]:.3f}  {w}')
    # (281g) 1: both letters' area p5 / p50 / p95 (view a, view b, pooled), the same level rule (variety's boot over places, 4 000 draws, seed 59, 99 %; word())
    xa, _ = VA.rowdata(R, VA.ROWS[0][3]); T['quantiles'] = []
    for qq in (5, 50, 95):
        rng = np.random.default_rng(VA.BSEED); S = np.array([np.nanpercentile(xa[np.concatenate([idx[i] for i in rng.integers(0, len(g_), len(g_))])], qq) for _ in range(VA.NB)])
        bq = dict(v=float(np.nanpercentile(xa, qq)), lo=float(np.percentile(S, .5)), hi=float(np.percentile(S, 99.5))); bq['M'] = .5 * (bq['hi'] - bq['lo'])
        for ar in ('U', 'D'):
            for vw in ('a', 'b', 'ab'):
                sel = [v['shape'][0] for v, m in zip(V, arm == ar) if m and (vw == 'ab' or v['view'] == vw)]
                if not sel: continue
                pq = float(np.percentile(sel, qq)); w = VA.word(pq, bq); T['quantiles'].append(dict(row=f'K area p{qq}', arm=ar, view=vw, paint=pq, real=bq['v'], lo=bq['lo'], hi=bq['hi'], M=bq['M'], word=w))
                L.append(f'QUANT K area p{qq:<3d} {ar} view {vw:2s} paint {pq:8.1f}  real {h} {bq["v"]:8.1f} [{bq["lo"]:.1f}, {bq["hi"]:.1f}]  {w}')
    T['median_material_D'] = [m['row'] for m in T['medians'] if m['arm'] == 'D' and m['level_word'] == 'MATERIAL']
    L.append(f'(283) MATERIAL median offsets on D: {T["median_material_D"] or "none"}')
    T['_meta'] = dict(code=md5f(os.path.abspath(__file__)), variety=a.variety_md5, bands=md5f(VA.BANDS), views={os.path.basename(f_): md5f(f_) for f_ in a.views.split(',')}, dials_file=sorted(dfs)[0], k=[min(cov), max(cov)], half=h, side=a.side)
    json.dump(T, open(out + '.json', 'w'), indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)); open(out + '.txt', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L)); print(f'GRADE_{a.tag}.json {md5f(out + ".json")}')
if __name__ == '__main__': main()
