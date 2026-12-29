"""lab inkphys loop/round.py: one round = one or two painter versions on the same fresh draws, against the same real letters.
round.py plan ROUND HALF V1          -> ROUND/TASKS_HALF_V1.json: V1 and the controls;   plan ROUND HALF V1,V2 -> TASKS_HALF_V2.json: V2 alone, on V1's draws (counts only printed)      files: ROUND/F_REAL_HALF.npz, ROUND/F_<V>_HALF.npz (feat.py), ROUND/F_PLANT_HALF.npz (the same real letters, a 3 px cut in half of them)
Every comparison has its balanced feature file X (bal.py), made between plan and fit.
round.py read ROUND V1[,V2] [HALVES] -> ROUND/READ_<V1>[_<V2>].json: controls first; if one fails, no painted number is printed or saved. Then device.py's checks: if one fails, the CNN cells give no word and no number.   V1 = the older version (OFF), V2 = the newer (ON)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import device
NG, NC, RG, RC, RATIO = 5, 3, 24, 24, 2; FR = ('crop', 'window'); PLANT = 'PLANT'
SHAPE = ('area', 'stroke_w', 'bbox_h', 'bbox_w', 'solidity')
def groups(nm):
    g = {}
    for n in nm:
        k = 'outline shape' if n in SHAPE or n.startswith('ol_') else 'fine texture' if n.startswith('FINE') else 'middle texture' if n.startswith('MID') else 'surround (3-20 px outside)' if n.startswith(('rimfar', 'halo')) or n in ('edge_3_5', 'edge_5_8', 'edge_8_11', 'edge_11_14', 'edge_14_20') else 'edge (6 px inside to 3 px outside)' if n.startswith('edge') else 'papyrus background' if n.startswith(('bg_', 'far_')) else 'grey spread inside the letter' if n.startswith('in_') else 'strength by depth'
        g.setdefault(k, []).append(n)
    return g
def lean(rd): return os.path.basename(os.path.normpath(rd)).startswith(('final', 'mock'))          # the final word and its rehearsal: no ranked gaps, no 104-feature print (no painter change may be tuned on the odd places, the judge 12:35:07)
def seed0(rd): return int(hashlib.md5(rd.encode()).hexdigest()[:6], 16) % 100000 * 100          # new classifiers and folds every round
def plan(rd, half, vs):
    D = f'{HERE}/{rd}'; f = lambda v: f'{D}/F_{v}_{half}.npz'; R = np.load(f('REAL')); pl = R['place']; n = len(pl); s0 = seed0(os.path.basename(rd)); T = []; G = groups(R['names'].tolist()); allf = R['names'].tolist()
    pick = {}; key = None
    for v in vs:          # painted letters per place: at most RATIO x the place's real letters, the same draws for both versions where both have them
        Z = np.load(f(v)); p = Z['place']; ks = [tuple(x) for x in zip(Z['k'].tolist(), Z['pair'].tolist(), Z['view'].tolist())]; r = np.random.default_rng([s0, 5]); out = []
        order = {q: j for j, q in enumerate(sorted(set(ks), key=lambda q: hashlib.md5(f'{rd}|{q}'.encode()).hexdigest()))}
        for u in np.unique(pl): j = np.flatnonzero(p == u); out += sorted(j.tolist(), key=lambda i: (key is not None and ks[i] not in key, order[ks[i]]))[:RATIO * int((pl == u).sum())]
        pick[v] = sorted(out); key = key or {ks[i] for i in out}; print(half, v, f'painted {len(p)} -> used {len(out)}', f'same draws as {vs[0]}: {sum(ks[i] in key for i in out)}')
    al = list(range(n)); print(half, 'real', n, 'places', len(set(pl.tolist())))
    add = lambda name, fr, s, A, ia, B, ib, fam, feats=None: T.append(dict(id=f'{name}|{fr}|{s}', A=A, ia=ia, B=B, ib=ib, frame=fr, seed=s0 + s, fam=fam, X=f'{D}/X_{half}_{name.split(":")[0]}_{s}.npz') | (dict(feats=feats) if feats else {}))
    for fr in FR:
        for v in vs[-1:]:          # one task file per version, so the older version can be fitted while the newer is still being painted
            for s in range(NG): add(v, fr, s, f('REAL'), al, f(v), pick[v], ['gbm', 'cnn'] if s < NC else ['gbm'])
            for s in range(0 if lean(rd) else 2): add(f'{v}:filed104', fr, s, f('REAL'), al, f(v), pick[v], ['gbm'], [x for x in allf if not x.startswith('ol_')])
            for g, fs in ({} if lean(rd) else G).items():
                for s in range(2): add(f'{v}:only:{g}', fr, s, f('REAL'), al, f(v), pick[v], ['gbm'], fs); add(f'{v}:without:{g}', fr, s, f('REAL'), al, f(v), pick[v], ['gbm'], [x for x in allf if x not in fs])
        for s in range(RG if len(vs) == 1 else 0):          # the controls live in the first version's file
            r = np.random.default_rng([s0, 42, s]); h = np.zeros(n, bool)
            for u in np.unique(pl): j = r.permutation(np.flatnonzero(pl == u)); h[j[:len(j) // 2 + int(len(j) % 2 and r.random() < .5)]] = True
            a, b = np.flatnonzero(~h).tolist(), np.flatnonzero(h).tolist(); add('RR', fr, s, f('REAL'), a, f('REAL'), b, ['gbm', 'cnn'] if s < RC else ['gbm'])
            if s < 3: add("PLANT", fr, s, f("REAL"), a, f(PLANT), b, ["gbm", "cnn"] if s < 2 else ["gbm"])
    json.dump(dict(round=rd, half=half, versions=vs, code=md5f(os.path.abspath(__file__)), tasks=T), open(f'{D}/TASKS_{half}_{vs[-1]}.json', 'x')); print('tasks', len(T), 'cnn', sum('cnn' in t['fam'] for t in T))
def guarded(w, m):
    """the judge 11:26:53, 11:32:31: a real-against-real mean below .485 blocks REACHED in that cell, above .515 it blocks NOT REACHED"""
    return 'CANNOT TELL' if (w == 'REACHED' and m < .485) or (w == 'NOT REACHED' and m > .515) else w
def read(rd, vs, halves=('P4A', 'P4B'), drop=(), tag=''):
    import glob; D = f'{HERE}/{rd}'; out = dict(tag=tag, windows_left_out=len(drop), round=rd, versions=vs, code={k: md5f(f'{HERE}/{k}.py') for k in ('common', 'crops_loop', 'feat', 'fit', 'read', 'round', 'fitcnn', 'cnn3', 'device')}, cells={}, controls={}); C_ = {}; ok = True
    for h in halves:
        L, B = gather([f'{D}/TASKS_{h}_{v}.json' for v in vs], {f: sorted(sum([glob.glob(f'{D}/P_{f}_{h}_{v}_*.npz') for v in vs], [])) for f in ('gbm', 'cnn')}, drop)
        for fam in ('gbm', 'cnn'):
            for fr in FR:
                r = rr(L[fam, 'RR', fr], B); len(r['seeds']) == {'gbm': RG, 'cnn': RC}[fam] or stop('24 real-against-real repeats expected'); q = Cell(L[fam, 'PLANT', fr], B); c1 = abs(r['mean'] - .5) <= .03; c2 = q.lo > r['mean'] and q.lo > .5; ok &= c1 and c2; out['controls'][f'{h} {fam} {fr}'] = dict(real_vs_real=r, planted=q.d(), c1=c1, c2=c2); C_[h, fam, fr] = (r, L, B)
    if 'v2' in vs and 'P4A' in halves:          # c3: v2 re-read with the filed 104 features lands near its filed P4A values
        for fr, was in (('crop', .674), ('window', .685)): c = Cell(C_['P4A', 'gbm', fr][1]['gbm', 'v2:filed104', fr], C_['P4A', 'gbm', fr][2]); c3 = abs(c.auc - was) <= .06; ok &= c3; out['controls'][f'v2 re-read P4A {fr}'] = dict(c.d(), filed=was, c3=c3)
    print('CONTROLS'); [print(' ', k, v['auc'], 'filed', v['filed'], 'PASS' if v['c3'] else 'FAIL') for k, v in out['controls'].items() if 'c3' in v]; [print(' ', k, 'RR mean', v['real_vs_real']['mean'], [v['real_vs_real']['lo'], v['real_vs_real']['hi']], 'PASS' if v['c1'] else 'FAIL', '| planted', v['planted']['auc'], [v['planted']['lo'], v['planted']['hi']], 'PASS' if v['c2'] else 'FAIL') for k, v in out['controls'].items() if 'c1' in v]
    fo = f'{D}/READ_{"_".join(vs)}{tag}.json'; os.path.exists(fo) and stop('exists: one reading')
    if not ok: out['WORD'] = 'NO WORD (control)'; json.dump(out, open(fo, 'w'), indent=1); print(out['WORD'], fo, md5f(fo)); return
    dev = out['device'] = device.check(D, vs, halves); print('DEVICE CHECKS (CNN)'); [print(' ', k, x) for k, x in dev.items()]; dok = set(dev.values()) == {'PASS'}; dok or print('CNN CELLS: NO WORD (device check)')
    C_ = {k: x for k, x in C_.items() if k[1] == 'gbm' or dok}          # a failed device check: no CNN number is computed, printed or saved
    cell = {(v,) + k: Cell(C_[k][1][k[1], v, k[2]], C_[k][2]) for v in vs for k in C_}
    for v in vs:
        w = {}
        for k in C_: c = cell[(v,) + k]; w[k] = guarded(word_target(c, C_[k][0]), C_[k][0]['mean']); out['cells'][f'{v} | {" ".join(k)}'] = c.d() | dict(real_vs_real=[C_[k][0]['lo'], C_[k][0]['hi']], word=w[k], reached_but_above_half=bool(w[k] == 'REACHED' and c.auc - 2.73 * c.se > .5)); print(f'{v:12s} {" ".join(k):18s} AUC {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]  real-vs-real [{C_[k][0]["lo"]:.3f}, {C_[k][0]["hi"]:.3f}]  {w[k]}  | smallest gap above .50 seen at 80 %: {2.8 * c.se:.3f}' + (' | inside real-vs-real, but above .50 beyond noise' if w[k] == 'REACHED' and c.auc - 2.73 * c.se > .5 else ''))
        s = set(w.values()); out[f'TARGET {v}'] = 'REACHED' if s == {'REACHED'} and dok else 'NOT REACHED' if 'NOT REACHED' in s else 'CANNOT TELL'; print('TARGET', v, out[f'TARGET {v}'])
        if lean(rd): continue
        for h in halves:
            for fr in FR: c = Cell(C_[h, 'gbm', fr][1]['gbm', f'{v}:filed104', fr], C_[h, 'gbm', fr][2]); out['cells'][f'{v} | {h} gbm {fr} | filed 104 features, beside'] = c.d(); print(f'  beside, the filed 104 features: {h} {fr} {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]' + (' (v2 filed on P4A: .674 crop, .685 window)' if v == 'v2' and h == 'P4A' else ''))
        rank = []
        for g in groups(np.load(f'{D}/F_REAL_{halves[0]}.npz')['names'].tolist()):
            e = {}
            for h in halves:
                for fr in FR: _, L, B = C_[h, 'gbm', fr]; full = Cell(L['gbm', v, fr][:2], B); o, wo = Cell(L['gbm', f'{v}:only:{g}', fr], B), Cell(L['gbm', f'{v}:without:{g}', fr], B); x = diff(full, wo); e[f'{h} {fr}'] = dict(alone=round(o.auc, 3), alone_lo=round(o.lo, 3), lost_without=x['d'], lost_lo=x['lo'])
            rank.append((float(np.mean([(q['alone'] - .5 + q['lost_without']) / 2 for q in e.values()])), g, e))
        rank.sort(key=lambda q: -q[0]); out[f'RANK {v}'] = [dict(group=g, score=round(s_, 4), cells=e) for s_, g, e in rank]; print('RANKED GAPS', v); [print(f'  {s_:+.3f} {g:36s}', ' '.join(f'{k}: alone {q["alone"]:.3f} lost {q["lost_without"]:+.3f};' for k, q in e.items())) for s_, g, e in rank]
    if len(vs) == 2:
        ds = {}
        for k in C_: ds[k] = d = diff(cell[(vs[1],) + k], cell[(vs[0],) + k]); print(f'{vs[1]} - {vs[0]} {" ".join(k):18s} {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]  smallest change seen at 80 %: {d["mde80"]:.3f}')
        out['ON_minus_OFF'] = {' '.join(k): d for k, d in ds.items()}; out['WORD'] = word_onoff(list(ds.values())) if dok else 'NO WORD (device check)'; print('WORD', vs[1], 'against', vs[0] + ':', out['WORD'])
    json.dump(out, open(fo, 'w'), indent=1); print(fo, md5f(fo))
if __name__ == '__main__':
    a = sys.argv[1:]; plan(a[1], a[2], a[3].split(',')) if a[0] == 'plan' else read(a[1], a[2].split(','), tuple(a[3].split(',')) if len(a) > 3 else ('P4A', 'P4B'))
