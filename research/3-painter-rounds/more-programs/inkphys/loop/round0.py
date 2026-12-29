"""lab inkphys loop/round0.py: 'round 0: features only, no word' (the judge 09:14:18). Reads the feature classifier's scores of v2 and v4 on k 400000-401199: controls first (any failure = no painted number), then the ranked gaps. It never opens a CNN score and gives no word on the target or on ON against OFF.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import glob, importlib.util as iu
_s = iu.spec_from_file_location('rnd', f'{HERE}/round.py'); RD = iu.module_from_spec(_s); _s.loader.exec_module(RD); FR, groups = RD.FR, RD.groups
def gather_gbm(D, h, vs):
    fs = [f'{D}/TASKS_{h}_{v}.json' for v in vs]; T = json.dumps; J = {md5f(f): json.load(open(f))['tasks'] for f in fs}; P = {}; pc = {}; pl = lambda f: pc.setdefault(f, np.load(f)['place']); out = {}
    for f in sum([sorted(glob.glob(f'{D}/P_gbm_{h}_{v}_*.npz')) for v in vs], []):
        z = np.load(f); str(z['tasks_md5']) in J or stop('scores of other tasks: ' + f); [(k in P and stop('double ' + k), P.__setitem__(k, z[k])) for k in z.files if '|' in k]
    for t in sum(J.values(), []):
        t['id'] in P or stop('missing ' + t['id']); a, b = t['ia'], t['ib']; n, fr, _ = t['id'].split('|'); out.setdefault((n, fr), []).append((np.r_[np.zeros(len(a)), np.ones(len(b))], P[t['id']], np.r_[pl(t['A'])[a], pl(t['B'])[b]]))
    return out, sorted({x for t in sum(J.values(), []) for f in (t['A'], t['B']) for x in pl(f).tolist()})
def main(rd, vs, halves):
    D = f'{HERE}/{rd}'; fo = f'{D}/ROUND0_{"_".join(vs)}.json'; os.path.exists(fo) and stop('exists: one reading'); out = dict(tag='round 0: features only, no word', versions=vs, code={k: md5f(f'{HERE}/{k}.py') for k in ('round0', 'read', 'round', 'fit', 'feat', 'common', 'crops_loop')}, controls={}, cells={}); C = {}; ok = True
    for h in halves:
        L, pl = gather_gbm(D, h, vs); B = Boot(np.array(pl))
        for fr in FR: r = rr(L['RR', fr], B); q = Cell(L['PLANT', fr], B); c1, c2 = abs(r['mean'] - .5) <= .03, q.lo > max(.5, r['mean']); ok &= c1 and c2; out['controls'][f'{h} {fr}'] = dict(real_vs_real=r, planted=q.d(), c1=c1, c2=c2); C[h, fr] = (r, L, B); print(f'{h} {fr:6s} real-vs-real mean {r["mean"]:.3f} [{r["lo"]:.3f}, {r["hi"]:.3f}] {"PASS" if c1 else "FAIL"} | planted {q.auc:.3f} [{q.lo:.3f}, {q.hi:.3f}] {"PASS" if c2 else "FAIL"}')
    if 'v2' in vs and 'P4A' in halves:
        for fr, was in (('crop', .674), ('window', .685)): c = Cell(C['P4A', fr][1]['v2:filed104', fr], C['P4A', fr][2]); c3 = abs(c.auc - was) <= .06; ok &= c3; out['controls'][f'v2 re-read P4A {fr}'] = dict(c3=c3, filed=was) | (c.d() if c3 else {}); print(f'v2 re-read P4A {fr}:', f'{c.auc:.3f} (filed {was}) PASS' if c3 else 'FAIL')
    out['controls_pass'] = bool(ok)
    if not ok: json.dump(out, open(fo, 'w'), indent=1); print('A CONTROL FAILED: no painted number', fo, md5f(fo)); return
    nm = np.load(f'{D}/F_REAL_{halves[0]}.npz')['names'].tolist()
    for v in vs:
        print(f'\n{v}: all features'); full = {k: Cell(C[k][1][v, k[1]], C[k][2]) for k in C}
        for k, c in full.items(): f = Cell(C[k][1][f'{v}:filed104', k[1]], C[k][2]); out['cells'][f'{v} {" ".join(k)}'] = dict(all=c.d(), filed104=f.d(), real_vs_real=[C[k][0]['lo'], C[k][0]['hi']]); print(f'  {" ".join(k):11s} AUC {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}] | filed 104 features {f.auc:.3f} | real-vs-real [{C[k][0]["lo"]:.3f}, {C[k][0]["hi"]:.3f}]')
        rank = []
        for g in groups(nm):
            e = {}
            for (h, fr), (_, L, B) in C.items(): two = Cell(L[v, fr][:2], B); o, w = Cell(L[f'{v}:only:{g}', fr], B), Cell(L[f'{v}:without:{g}', fr], B); x = diff(two, w); e[f'{h} {fr}'] = dict(alone=round(o.auc, 3), alone_lo=round(o.lo, 3), alone_hi=round(o.hi, 3), lost_without=x['d'], lost_lo=x['lo'], lost_hi=x['hi'])
            rank.append((float(np.mean([(q['alone'] - .5 + q['lost_without']) / 2 for q in e.values()])), g, e))
        rank.sort(key=lambda q: -q[0]); out[f'RANK {v}'] = [dict(group=g, score=round(s, 4), cells=e) for s, g, e in rank]; print(f'  ranked groups (alone AUC [interval] / AUC lost without it):')
        for s, g, e in rank: print(f'  {s:+.3f} {g:34s}' + '  '.join(f'{k}: {q["alone"]:.3f} [{q["alone_lo"]:.3f}, {q["alone_hi"]:.3f}] / {q["lost_without"]:+.3f}' for k, q in e.items()))
    json.dump(out, open(fo, 'w'), indent=1); print('\n' + fo, md5f(fo))
if __name__ == '__main__': a = sys.argv[1:]; main(a[0], a[1].split(','), a[2].split(',') if len(a) > 2 else ['P4A', 'P4B'])
