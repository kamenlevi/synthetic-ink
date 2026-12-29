"""lab inkphys loop/screen.py: the painter screen (the judge 10:13:35, 11:00:55). Features only, one run, NO WORD about .50: which version goes forward. Used draws k 400000-401199, even places, both halves; folds, donor guard, statistics and planted letters are the round's.
Per version and half: outline shape alone and all features, both depth frames, 5 repeats, the same draws where the versions have them. Decision, filed by the judge: v5ct goes forward only if its outline-alone AUC is at least .01 below v4ro1's on both halves; v6apart takes its place only if it is at least .01 below v4ro1 AND v5ct on both halves. If the chosen version's all-features AUC is above v4ro1's on both halves: a new ask to the judge. Every comparison is on the MEAN of the two depth frames per half, both frames printed (the judge 12:19:28).
"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import round as RD, maskctl as MC
def plan(rd, h, vs):
    D = f'{HERE}/{rd}'; RD.plan(rd, h, vs[:1]); f0 = f'{D}/TASKS_{h}_{vs[0]}.json'; J = json.load(open(f0)); os.remove(f0); ref = {t['id']: t for t in J['tasks']}; nm = np.load(f'{D}/F_REAL_{h}.npz')['names'].tolist(); G = RD.groups(nm)['outline shape']; T = [t | dict(fam=['gbm']) for t in J['tasks'] if t['id'].split('|')[0] in ('RR', 'PLANT')]; pl = np.load(f'{D}/F_REAL_{h}.npz')['place']; key = None; s0 = RD.seed0(os.path.basename(rd))
    for v in vs:          # painted letters: round.plan's own pick, every version on the first one's draws where it has them
        Z = np.load(f'{D}/F_{v}_{h}.npz'); p = Z['place']; ks = [tuple(x) for x in zip(Z['k'].tolist(), Z['pair'].tolist(), Z['view'].tolist())]; order = {q: j for j, q in enumerate(sorted(set(ks), key=lambda q: hashlib.md5(f'{rd}|{q}'.encode()).hexdigest()))}; out = []
        for u in np.unique(pl): j = np.flatnonzero(p == u); out += sorted(j.tolist(), key=lambda i: (key is not None and ks[i] not in key, order[ks[i]]))[:RD.RATIO * int((pl == u).sum())]
        out = sorted(out); key = key or {ks[i] for i in out}; v == vs[0] and (out == ref[f'{v}|crop|0']['ib'] or stop('pick differs from round.plan')); print(h, v, 'used', len(out), 'same draws as', vs[0], sum(ks[i] in key for i in out))
        for fr in RD.FR:
            for s in range(5): b = dict(A=f'{D}/F_REAL_{h}.npz', ia=list(range(len(pl))), B=f'{D}/F_{v}_{h}.npz', ib=out, frame=fr, seed=s0 + s, fam=['gbm']); T.append(dict(id=f'{v}|{fr}|{s}', **b)); T.append(dict(id=f'{v}:outline|{fr}|{s}', feats=G, **b))
    json.dump(dict(round=rd, half=h, versions=vs, code=md5f(os.path.abspath(__file__)), tasks=T), open(f'{D}/TASKS_{h}_SCREEN.json', 'x')); print(h, 'tasks', len(T))
def decide(ol, al, vs):
    """ol, al: {(version, half): AUC}; vs = [v4, v5ct, v6apart]"""
    lower = lambda a, b: all(ol[a, h] <= ol[b, h] - .01 for h in ('P4A', 'P4B')); v4, v5 = vs[0], vs[1]; pick = v5 if lower(v5, v4) else v4
    if len(vs) > 2 and lower(vs[2], v4) and lower(vs[2], v5): pick = vs[2]
    return pick, pick != v4 and all(al[pick, h] > al[v4, h] for h in ('P4A', 'P4B'))
def read(rd, vs):
    D = f'{HERE}/{rd}'; fo = f'{D}/SCREEN.json'; os.path.exists(fo) and stop('exists: one reading'); out = dict(round=rd, versions=vs, code=md5f(os.path.abspath(__file__)), controls={}, cells={}, shares={}); C = {}; ok = True
    for h in ('P4A', 'P4B'):
        f = f'{D}/TASKS_{h}_SCREEN.json'; L, B = gather([f], dict(gbm=sorted(glob.glob(f'{D}/P_gbm_{h}_SCREEN_*.npz'))))
        for fr in RD.FR: r = rr(L['gbm', 'RR', fr], B); q = Cell(L['gbm', 'PLANT', fr], B); c = abs(r['mean'] - .5) <= .03 and q.lo > max(.5, r['mean']); ok &= bool(c); out['controls'][f'{h} {fr}'] = dict(real_vs_real=r, planted=q.d(), PASS=bool(c)); print(h, fr, f'real against real {r["mean"]:.3f}, planted {q.auc:.3f} [{q.lo:.3f}, {q.hi:.3f}]', 'PASS' if c else 'FAIL')
        for v in vs: C[v, h, 'outline, crop'] = Cell(L['gbm', f'{v}:outline', 'crop'], B); C[v, h, 'outline, window'] = Cell(L['gbm', f'{v}:outline', 'window'], B); C[v, h, 'all, crop'] = Cell(L['gbm', v, 'crop'], B); C[v, h, 'all, window'] = Cell(L['gbm', v, 'window'], B)
        T = {t['id']: t for t in json.load(open(f))['tasks']}; R = np.load(f'{D}/F_REAL_{h}.npz'); out['shares'][f'{h} real'] = float(MC.near(R['other'].astype(bool), R['K'].astype(bool)).mean())
        for v in vs: t = T[f'{v}|crop|0']; z = np.load(t['B']); out['shares'][f'{h} {v}'] = float(MC.near(z['other'][t['ib']].astype(bool), z['K'][t['ib']].astype(bool)).mean())
    if not ok: out['SCREEN'] = 'NO SCREEN (control)'; json.dump(out, open(fo, 'x'), indent=1); print(out['SCREEN'], md5f(fo)); return
    print('letters with masked other ink within 20 px:', {k: round(x, 3) for k, x in out['shares'].items()})
    for h in ('P4A', 'P4B'):
        for w in ('outline, crop', 'outline, window', 'all, crop', 'all, window'):
            for v in vs: c = C[v, h, w]; d = diff(c, C[vs[0], h, w]) if v != vs[0] else None; out['cells'][f'{v} | {h} | {w}'] = c.d() | dict(minus_first=d); print(f'{h} {w:14s} {v:8s} {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]' + (f'  minus {vs[0]} {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]' if d else ''))
    ol, al = ({(v, h): (C[v, h, f'{w}, crop'].auc + C[v, h, f'{w}, window'].auc) / 2 for v in vs for h in ('P4A', 'P4B')} for w in ('outline', 'all')); out['means'] = {f'{v} | {h}': dict(outline=round(ol[v, h], 4), all=round(al[v, h], 4)) for v, h in ol}; print('means of the two frames, outline alone / all:', {k: (x['outline'], x['all']) for k, x in out['means'].items()}); p, ask = decide(ol, al, vs); out['GOES FORWARD'] = p; out['new_ask'] = bool(ask); json.dump(out, open(fo, 'x'), indent=1); print('GOES FORWARD:', p, '| all-features AUC (mean of both frames) above v4 on both halves:', 'YES, new ask to the judge' if ask else 'no', '| a screen, no word', fo, md5f(fo))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]
    if a[0] == 'selftest':
        o = lambda a4, b4, a5, b5, a6, b6: {('4', 'P4A'): a4, ('4', 'P4B'): b4, ('5', 'P4A'): a5, ('5', 'P4B'): b5, ('6', 'P4A'): a6, ('6', 'P4B'): b6}; V = ['4', '5', '6']; z = o(.6, .6, .6, .6, .6, .6)
        k = [decide(o(*x), z, V)[0] for x in ((.63, .63, .60, .60, .58, .58), (.63, .63, .60, .60, .595, .58), (.63, .63, .60, .625, .60, .60), (.63, .63, .60, .625, .58, .61), (.63, .63, .63, .63, .63, .63))]; q = decide(o(.63, .63, .6, .6, .6, .6), o(.6, .6, .61, .61, .6, .6), V); print(k, q, 'TEST', 'PASS' if k == ['6', '5', '4', '6', '4'] and q == ('5', True) else 'FAIL')
    elif a[0] == 'plan': plan(a[1], a[2], a[3].split(','))
    else: read(a[1], a[2].split(','))
