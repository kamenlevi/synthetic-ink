"""lab inkphys loop/screen7.py: the painter screen of Mon 21 Dec, evening. Features only, one run, NO WORD about .50: which version goes forward. Rule: ASK_V7_SHAPES.md de739ac1 (rules 1 to 6), as read by the judge 13:46:57 (AMEND_V7.md 7e65ddcc). screen.py 5c80fefe stays as it was.
Five versions on one fresh block, k 402400-403599, even places, both halves: v4ro1 (the incumbent), v6apart, and the ladder v7new, v7wt, v7turn. Same real letters, features, folds, donor guard, planted cut and statistics as the last screen (revision 4's files in loop/, unbalanced masks). One difference: 24 real-against-real repeats, not 12 (the judge 12:43:23, one design).
Numbers: AUC of outline shape alone and of all features; for every decision the mean of the two depth frames, per half.
1 PASSES: outline alone at least .01 below v4ro1 AND not above v6apart, on both halves.   2 LADDER: the earliest passing step is the pick; a later step replaces the current pick only if it passes and is at least .01 below that pick on both halves.
3 NEW ASK: the pick's all-features AUC is above v4ro1's on both halves (flagged for every candidate).   4 NONE passes: v4ro1 stays, v6apart is only printed.   5 FASTEVAL's ranking is printed by its own lab, not here.   6 Differences under about .03 are noise.
Beside, no word (the judge 13:46:57): the outline alone from the features the weights did NOT aim at.
"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import round as RD, maskctl as MC
RD.RG = 24; BASE, REF, LADDER = 'v4ro1', 'v6apart', ('v7new', 'v7wt', 'v7turn'); VS = (BASE, REF) + LADDER; HS = ('P4A', 'P4B'); K0, K1 = 402400, 403600; EPS = 1e-9          # EPS: exactly .01 counts as .01
AIMED = ('area', 'bbox_h', 'bbox_w', 'solidity', 'ol_ecc', 'ol_compact', 'ol_width_max')          # fit_w.py 7fad9f81, FIT
SETS = {'outline': None, 'untargeted': None, 'all': None}
def plan(rd, h):
    D = f'{HERE}/{rd}'; T0 = table(); fr_ = f'{D}/F_REAL_{h}.npz'; R = np.load(fr_); pl = R['place']; nm = R['names'].tolist(); G = RD.groups(nm)['outline shape']; set(AIMED) <= set(G) or stop('outline features'); U = [x for x in G if x not in AIMED]
    for v in VS: z = np.load(f'{D}/F_{v}_{h}.npz'); (K0 <= z['k'].min() and z['k'].max() < K1) or stop(f'{v}: other draws'); all(T0[w][2] == 'LOOP' and T0[w][0] == h for w in set(z['win'].tolist()) | set(R['win'].tolist())) or stop(f'{v}: letters of other places'); z['names'].tolist() == nm or stop(f'{v}: other features')
    RD.plan(rd, h, [BASE]); f0 = f'{D}/TASKS_{h}_{BASE}.json'; J = json.load(open(f0)); os.remove(f0); ref = {t['id']: t for t in J['tasks']}; T = [t | dict(fam=['gbm']) for t in J['tasks'] if t['id'].split('|')[0] in ('RR', 'PLANT')]; key = None; s0 = RD.seed0(os.path.basename(rd))
    for v in VS:          # painted letters: round.plan's own pick, every version on v4ro1's draws where it has them
        Z = np.load(f'{D}/F_{v}_{h}.npz'); p = Z['place']; ks = [tuple(x) for x in zip(Z['k'].tolist(), Z['pair'].tolist(), Z['view'].tolist())]; order = {q: j for j, q in enumerate(sorted(set(ks), key=lambda q: hashlib.md5(f'{rd}|{q}'.encode()).hexdigest()))}; out = []
        for u in np.unique(pl): j = np.flatnonzero(p == u); out += sorted(j.tolist(), key=lambda i: (key is not None and ks[i] not in key, order[ks[i]]))[:RD.RATIO * int((pl == u).sum())]
        out = sorted(out); key = key or {ks[i] for i in out}; v == BASE and (out == ref[f'{v}|crop|0']['ib'] or stop('pick differs from round.plan')); print(h, v, 'painted', len(p), 'used', len(out), 'same draws as', BASE, sum(ks[i] in key for i in out), '| donor outlines', len(set(Z['comp'][out].tolist())))
        for fr in RD.FR:
            for s in range(5): b = dict(A=fr_, ia=list(range(len(pl))), B=f'{D}/F_{v}_{h}.npz', ib=out, frame=fr, seed=s0 + s, fam=['gbm']); T += [dict(id=f'{v}|{fr}|{s}', **b), dict(id=f'{v}:outline|{fr}|{s}', feats=G, **b), dict(id=f'{v}:untargeted|{fr}|{s}', feats=U, **b)]
    json.dump(dict(round=rd, half=h, versions=VS, code=md5f(os.path.abspath(__file__)), outline=G, untargeted=U, tasks=T), open(f'{D}/TASKS_{h}_SCREEN7.json', 'x')); print(h, 'tasks', len(T), '| outline features', len(G), '| not aimed at:', U)
def decide(ol, al):
    """ol, al: {(version, half): AUC, mean of the two frames} -> (goes forward, new ask?, {candidate: passes?}, [what happened at each step])"""
    low = lambda a, b: all(ol[a, h] <= ol[b, h] - .01 + EPS for h in HS); ok = {v: low(v, BASE) and all(ol[v, h] <= ol[REF, h] + EPS for h in HS) for v in LADDER}; pick = None; say = []
    for v in LADDER:
        if not ok[v]: say.append(f'{v}: does not pass')
        elif pick is None: pick = v; say.append(f'{v}: passes, the pick')
        elif low(v, pick): say.append(f'{v}: passes and is at least .01 below {pick} on both halves, replaces it'); pick = v
        else: say.append(f'{v}: passes, but not .01 below {pick} on both halves')
    return pick or BASE, pick is not None and above(al, pick), ok, say
def above(al, v): return all(al[v, h] > al[BASE, h] for h in HS)
def read(rd):
    D = f'{HERE}/{rd}'; fo = f'{D}/SCREEN7.json'; os.path.exists(fo) and stop('exists: one reading'); me = md5f(os.path.abspath(__file__)); out = dict(round=rd, versions=VS, code=me, controls={}, cells={}, shares={}); C = {}; ok = True
    for h in HS:
        f = f'{D}/TASKS_{h}_SCREEN7.json'; J = json.load(open(f)); J['code'] == me or stop('tasks made by another screen7.py'); fs = sorted(glob.glob(f'{D}/P_gbm_{h}_SCREEN7_*.npz')); all(str(np.load(x)['code']) == md5f(f'{HERE}/fit.py') for x in fs) or stop('scores of another fit.py'); L, B = gather([f], dict(gbm=fs))
        for fr in RD.FR: r = rr(L['gbm', 'RR', fr], B); len(r['seeds']) == 24 or stop('24 repeats expected'); q = Cell(L['gbm', 'PLANT', fr], B); c = abs(r['mean'] - .5) <= .03 and q.lo > max(.5, r['mean']); ok &= bool(c); out['controls'][f'{h} {fr}'] = dict(real_vs_real=r, planted=q.d(), PASS=bool(c)); print(h, fr, f'real against real {r["mean"]:.3f}, planted {q.auc:.3f} [{q.lo:.3f}, {q.hi:.3f}]', 'PASS' if c else 'FAIL')
        for v in VS:
            for w in SETS:
                for fr in RD.FR: C[v, h, w, fr] = (L['gbm', v if w == 'all' else f'{v}:{w}', fr], B)
        T = {t['id']: t for t in J['tasks']}; R = np.load(f'{D}/F_REAL_{h}.npz'); out['shares'][f'{h} real'] = float(MC.near(R['other'].astype(bool), R['K'].astype(bool)).mean())
        for v in VS: t = T[f'{v}|crop|0']; z = np.load(t['B']); out['shares'][f'{h} {v}'] = float(MC.near(z['other'][t['ib']].astype(bool), z['K'][t['ib']].astype(bool)).mean())
    if not ok: out['SCREEN7'] = 'NO SCREEN (control)'; json.dump(out, open(fo, 'x'), indent=1); print(out['SCREEN7'], fo, md5f(fo)); return
    C = {k: Cell(*x) for k, x in C.items()}; sh = out['shares']; far = max(abs(sh[f'{h} {v}'] - sh[f'{h} {BASE}']) for h in HS for v in VS); print('letters with masked other ink within 20 px:', {k: round(x, 3) for k, x in sh.items()}, f'| largest difference to {BASE}: {100 * far:.1f} points', '' if far <= .05 else '(MORE THAN 5: tell the judge)')
    for h in HS:
        for w in SETS:
            for fr in RD.FR:
                for v in VS: c = C[v, h, w, fr]; d = None if v == BASE else diff(c, C[BASE, h, w, fr]); out['cells'][f'{v} | {h} | {w} | {fr}'] = c.d() | dict(minus_v4ro1=d); print(f'{h} {w:10s} {fr:6s} {v:8s} {c.auc:.3f} [{c.lo:.3f}, {c.hi:.3f}]' + (f'  minus {BASE} {d["d"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]' if d else ''))
    M = {w: {(v, h): float(np.mean([C[v, h, w, fr].auc for fr in RD.FR])) for v in VS for h in HS} for w in SETS}; out['means'] = {w: {f'{v} | {h}': round(x, 4) for (v, h), x in M[w].items()} for w in M}; print('MEANS OF THE TWO FRAMES, P4A / P4B')
    for v in VS: print(f'  {v:8s}', ' | '.join(f'{w} {M[w][v, "P4A"]:.4f} / {M[w][v, "P4B"]:.4f}' for w in SETS), '| all features above v4ro1 on both halves' if v != BASE and above(M['all'], v) else '')
    p, ask, okc, say = decide(M['outline'], M['all']); print('\n'.join(say)); out |= dict(passes=okc, ladder=say, new_ask=bool(ask)); out['GOES FORWARD'] = p; json.dump(out, open(fo, 'x'), indent=1); print('GOES FORWARD:', p, '(no candidate passes; the incumbent stays)' if p == BASE else '| needs a new ask to the judge first' if ask else '| no new ask needed', '| a screen, no word; differences under about .03 are noise |', fo, md5f(fo))
def selftest():
    def t(want, a, b=None, ask=False, al=None):
        """a = outline AUC per version (v4, v6, new, wt, turn) on P4A, b on P4B"""
        ol = {(v, h): x for h, q in zip(HS, (a, b or a)) for v, x in zip(VS, q)}; A = {(v, h): .60 for v in VS for h in HS} | (al or {}); r = decide(ol, A); return r[0] == want and r[1] == ask
    up = lambda v, *hs: {(v, h): .61 for h in hs}; v4 = BASE; n, w, u = LADDER
    k = [t(n, (.63, .61, .60, .60, .60)), t(v4, (.63, .61, .62, .62, .62)), t(w, (.63, .61, .60, .59, .585)), t(u, (.63, .61, .60, .59, .58)), t(n, (.63, .61, .60, .595, .591)), t(u, (.63, .61, .60, .595, .59)), t(w, (.63, .61, .62, .60, .60)), t(u, (.63, .61, .62, .62, .60)),
         t(n, (.63, .61, .60, .58, .58), (.63, .61, .60, .595, .595)), t(v4, (.63, .61, .60, .63, .63), (.63, .61, .625, .63, .63)), t(v4, (.61, .61, .605, .605, .605)), t(n, (.62, .61, .61, .62, .62)), t(v4, (.62, .60, .61, .61, .61)), t(v4, (.63, .55, .56, .57, .58)),
         t(n, (.63, .61, .60, .60, .60), ask=True, al=up(n, *HS)), t(n, (.63, .61, .60, .60, .60), al=up(n, 'P4A')), t(n, (.63, .61, .60, .60, .60), al=up(w, *HS)), t(v4, (.63, .61, .62, .62, .62), al=up(n, *HS)), t(u, (.63, .61, .60, .61, .59))]
    print(len(k), sum(k), 'TEST', 'PASS' if all(k) else 'FAIL', [i for i, x in enumerate(k) if not x])
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; selftest() if a[0] == 'selftest' else plan(a[1], a[2]) if a[0] == 'plan' else read(a[1])
