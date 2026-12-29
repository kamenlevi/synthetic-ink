"""lab inkphys loop/featread.py: the round's FEATURE cells alone, for the case that the CNN gives no word (RRCHECK FAIL; the judge 11:26:05: 'no CNN word and no number'). It opens no CNN score file. Statistics, controls, words, guards and ranking are the filed ones (read.py, round.py's groups, words_final.py's guard).
Words it can give: a cell's word; TARGET = NOT REACHED if any feature cell is, else CANNOT TELL (REACHED needs all 8 cells, so it can't come from 4). ON against OFF: never BETTER (that needs all 8); WORSE SOMEWHERE if any interval lies wholly above 0; else NOT SHOWN. The intervals are printed beside.
"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import read as RM, words_final as WF, round as RD
def feat_tasks(f): return [t | dict(fam=['gbm']) for t in json.load(open(f))['tasks'] if 'gbm' in t['fam']]
def gather_feat(D, h, vs):
    """read.gather on the feature tasks only"""
    fs = [f'{D}/TASKS_{h}_{v}.json' for v in vs]; real = RM.json
    class J: load = staticmethod(lambda fh: dict(tasks=feat_tasks(fh.name)))
    RM.json = J
    try: return gather(fs, dict(gbm=sorted(sum([glob.glob(f'{D}/P_gbm_{h}_{v}_*.npz') for v in vs], []))))
    finally: RM.json = real
def main(rd, vs):
    D = f'{HERE}/{rd}'; fo = f'{D}/FEATREAD.json'; os.path.exists(fo) and stop('exists: one reading'); me = md5f(os.path.abspath(__file__)); mock = rd.startswith('mock'); out = dict(round=rd, versions=vs, code=me, controls={}, cells={}); ok = True; C_ = {}
    if not mock:
        L = open(f'{HERE}/FEATREAD_YES.txt').read(); '[the judge]' in L and me[:8] in L or stop("no line of the judge naming this file"); json.load(open(f'{D}/RRCHECK.json'))['PASS'] is False or stop('RRCHECK passed: use round.py'); json.load(open(f'{HERE}/maskctl/READ_painted.json'))['WORD'] == 'CLOSED' or stop('feature mask control')
    G = json.load(open(f'{D}/FEATGUARD.json'))['cells']
    for h in ('P4A', 'P4B'):
        L, B = gather_feat(D, h, vs)
        for fr in RD.FR: r = rr(L['gbm', 'RR', fr], B); len(r['seeds']) == 12 or stop('12 repeats'); abs(r['mean'] - G[f'{h} gbm {fr}']['mean12']) < 2e-4 or stop('guard of other scores'); q = Cell(L['gbm', 'PLANT', fr], B); c = abs(r['mean'] - .5) <= .03 and q.lo > max(r['mean'], .5); ok &= bool(c); out['controls'][f'{h} gbm {fr}'] = dict(real_vs_real=r, planted=q.d(), PASS=bool(c)); C_[h, fr] = (r, L, B); print(f'{h} gbm {fr:6s} real-against-real {r["mean"]:.3f}, planted {q.auc:.3f} [{q.lo:.3f}, {q.hi:.3f}]', 'PASS' if c else 'FAIL')
    if 'v2' in vs:
        for fr, was in (('crop', .674), ('window', .685)): _, L, B = C_['P4A', fr]; c = Cell(L['gbm', 'v2:filed104', fr], B); c3 = abs(c.auc - was) <= .06; ok &= bool(c3); out['controls'][f'v2 re-read P4A {fr}'] = dict(c.d(), filed=was, PASS=bool(c3)); print(f'v2 re-read P4A {fr}', 'PASS' if c3 else 'FAIL')
    if not ok: out['WORD'] = 'NO WORD (control)'; json.dump(out, open(fo, 'x'), indent=1); print(out['WORD'], fo, md5f(fo)); return
    cell = {(v, h, fr): Cell(L['gbm', v, fr], B) for (h, fr), (r, L, B) in C_.items() for v in vs}; out['TARGET'] = {}
    for v in vs:
        w = {}
        for (h, fr), (r, L, B) in C_.items():
            k = f'{h} gbm {fr}'; c = cell[v, h, fr]; raw = word_target(c, r); w[k], why = WF.guard(raw, k, r['mean'], {}, 'CLOSED'); q = Cell(L['gbm', f'{v}:filed104', fr], B); out['cells'][f'{v} | {k}'] = c.d() | dict(real_vs_real=[r['lo'], r['hi']], before=raw, word=w[k], why=why, filed104=q.d()); print(f'{v:8s} {k:16s} AUC {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]  real-vs-real [{r["lo"]:.3f}, {r["hi"]:.3f}]  {w[k]}' + (f'  ({"; ".join(why)})' if why else '') + f' | filed 104 features {q.auc:.3f}')
        out['TARGET'][v] = t = 'NOT REACHED' if 'NOT REACHED' in w.values() else 'CANNOT TELL'; print('TARGET', v, t, '(4 feature cells; the CNN gives no word)'); rank = []
        for g in RD.groups(np.load(f'{D}/F_REAL_P4A.npz')['names'].tolist()):
            e = {}
            for (h, fr), (r, L, B) in C_.items(): full = Cell(L['gbm', v, fr][:2], B); o, wo = Cell(L['gbm', f'{v}:only:{g}', fr], B), Cell(L['gbm', f'{v}:without:{g}', fr], B); e[f'{h} {fr}'] = dict(alone=round(o.auc, 3), alone_lo=round(o.lo, 3), lost_without=diff(full, wo)['d'])
            rank.append((float(np.mean([(q['alone'] - .5 + q['lost_without']) / 2 for q in e.values()])), g, e))
        rank.sort(key=lambda q: -q[0]); out[f'RANK {v}'] = [dict(group=g, score=round(s, 4), cells=e) for s, g, e in rank]; print('RANKED GAPS', v, '(no word)'); [print(f'  {s:+.3f} {g:36s}', ' '.join(f'{k}: alone {q["alone"]:.3f} lost {q["lost_without"]:+.3f};' for k, q in e.items())) for s, g, e in rank]
    ds = {f'{h} gbm {fr}': diff(cell[vs[1], h, fr], cell[vs[0], h, fr]) for h, fr in C_}; [print(f'{vs[1]} - {vs[0]} {k:16s} {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]') for k, d in ds.items()]; out['ON_minus_OFF'] = ds; out['WORD'] = 'WORSE SOMEWHERE' if any(d['lo'] > 0 for d in ds.values()) else 'NOT SHOWN'; print('WORD', vs[1], 'against', vs[0] + ':', out['WORD'], '(BETTER needs all 8 cells)'); json.dump(out, open(fo, 'x'), indent=1); print(fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); main(sys.argv[1], sys.argv[2].split(','))
