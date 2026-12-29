"""seen2.py real1 | paint2 | read: the test page. Everything that reads and scores is wallreal.py 8dd8ee53 (passed by the checker); the painter is kill2.py 266d6216. CPU, one thread, under 1 GB."""
import sys, os, numpy as np; sys.path.insert(0, 'LABS/scale128/code'); import wallreal as W, kill2 as K, importlib.util as U
V9 = 'LABS/match/code/v9fn.py'; _s = U.spec_from_file_location('v9fn', V9); V = U.module_from_spec(_s); _s.loader.exec_module(V)      # lab match's version 9 paint, pinned below
W.md5f(W.__file__) == '8dd8ee53d0cd163c0413d6831227500a' and W.md5f(K.__file__) == '266d6216587142d81d82596892035447' and W.md5f(V9) == '344e3cab7bd8346940f9dde217a4eefb' or W.stop('pinned code changed')
W.ARMS.update(A10=('r2-a10-{s}', 'R2A10'), A40=('r2-a40-{s}', 'R2A40')); ST = dict(A10=(511, 512)); starts = lambda a: ST.get(a, W.SEEDS); READ = (('AR', W.SEEDS), ('DVA4', (511,)))
def look(kind, r):
    """a letter's look; 'P4' and '0139' redraw until the family gives that kind (0139's kind is the only one with depth shift below -1.5 and gain at most .3)"""
    if kind == 'blank': return dict(K.ONE, bright=0., gain=0., new=0.)
    while True:
        L = K.family(r); is139 = L['gain'] <= .3 and -4.5 <= L['dz'] <= -1.5 and L['bright'] >= .8 and L['gain'] > 0
        if kind == 'P4x3' and not is139: L = dict(L, bright=3 * L['bright'], gain=3 * L['gain']); break
        if kind != 'P4x3' and (kind == 'family' or (kind == '0139') == is139): break
    return L
KINDS = ('family', 'P4', '0139', 'P4x3', 'blank', 'old', 'v9')
def painter(E):
    near = W.patches(E, 1); SD = E['sd']; O = SD <= 0; S = W.surfaces(E['win'])
    return O, lambda kind: (lambda q: np.stack([V.paint9(b, SD[i], 906000 + int(i), 'B') for i, b in zip(q, near(q))])) if kind == 'v9' else (lambda q: np.stack([W.u8(b + W.today(b, SD[i] <= 0, SD[i], S[i], .75)) for i, b in zip(q, near(q).astype(np.float32))])) if kind == 'old' else (lambda q: np.stack([K.paint(*K.parts(b), SD[i], look(kind, r), r) for i, b, r in ((i, b, K.rng(893980, KINDS.index(kind), int(i))) for i, b in zip(q, near(q)))]))
def cmd_real1(): E, st, build = W.setup(); I = W.px_of(E, E['sd'] <= 0); [(W.one_set(build, 'near', [a], starts(a), W.patches(E, 1), st), W.one_set(build, 'letter', [a], starts(a), W.patches(E, 0), st, I)) for a in ('A40', 'A10')]; print('REAL1 DONE', W.clock())
def cmd_paint2(): E, st, build = W.setup(); O, get = painter(E); I = W.px_of(E, O); [W.one_set(build, f'K_{k}', [a], s, get(k), st, I) for k in KINDS for a, s in READ if a == 'AR' or k in ('family', 'P4x3', 'old')]; print('PAINT2 DONE', W.clock())
def table(E, rows, f):
    """rows {name: (ink scores per start, bare scores per start)} -> {name: (AUC, redraws, start variance)}; W's own auc, redraws and interval"""
    w = W.even(E['place'], f); D = W.draws(E['place'], E['seg'], f=f); V = {k: np.array([W.auc(x, y, w, w, E['win']) for x, y in zip(*v)]) for k, v in rows.items()}; s2 = float(np.mean([v.var(ddof=1) for v in V.values() if len(v) > 1])); o = {k: (V[k].mean(), [np.mean([W.boot_auc(x, y, d, E['win']) for x, y in zip(*rows[k])], 0) for d in D], s2 / len(V[k])) for k in rows}
    for k in rows: print('   ' + W.ln(k, W.interval(*o[k])) + f'   starts {np.round(V[k], 3).tolist()}')
    return o
def minus(o, a, b): e = W.interval(o[a][0] - o[b][0], [x - y for x, y in zip(o[a][1], o[b][1])], o[a][2] + o[b][2]); print('   ' + W.ln(f'{a} minus {b}', e)); return e
def cmd_read():
    E = W.letters(); I, J = W.px_of(E, E['sd'] <= 0), W.px_of(E, E['sd'] <= 0); print(f'{len(E["i"])} letters, {len(set(E["place"]))} places, {len(set(E["seg"]))} segments\n\n1. REAL clear letters against bare papyrus (chance .500), by what the reader was trained on')
    N = dict(PUB='PUB: 0 letters', A10='A10: 10 faint', A40='A40: 40 faint', AR='AR: 1,542 faint + the clear ink', DVA1='DVA1: 997 painted', DVA4='DVA4: 3,988 painted', DVA8='DVA8: 7,976 painted'); o = table(E, {t: ([W.got('letter', a, s) for s in starts(a)], [W.got('near', a, s, I) for s in starts(a)]) for a, t in N.items()}, W.enough(I)); [minus(o, N[a], N[b]) for a, b in (('A10', 'PUB'), ('A40', 'PUB'), ('AR', 'A40'), ('AR', 'DVA8'))]; real = o[N['AR']][0]
    print('\n2. The paint of the cloud test, as a reader of real ink sees it: painted against the same patches unpainted'); f = W.enough(J); R = {f'{a} on {k}': ([W.got(f'K_{k}', a, s) for s in ss], [W.got('near', a, s, J) for s in ss]) for k in KINDS for a, ss in READ if os.path.exists(f'{W.OUT}/WALL_K_{k}_{a}_{ss[0]}.npz')}; q = table(E, R, f); e = W.interval(*q['AR on family']); b = q['AR on blank'][0]
    print(f'   no paint through the same path reads {b:.4f}: ' + ('fine' if abs(b - .5) <= .01 else 'VOID')); print('WORD:', 'VOID' if abs(b - .5) > .01 else 'SEEN' if e[0] - e[1] > .75 else 'NOT SEEN' if e[0] + e[1] < .60 else 'PARTLY', f'| share of the way to real letters ({real:.3f}): {(e[0] - .5) / (real - .5):.0%}')
def cmd_test():
    """no reader: what the painter lays down, by kind"""
    E, st, _ = W.setup(); O, get = painter(E); near = W.patches(E, 1); q = np.arange(24); B = near(q).astype(float); I = [o & W.MID for o in O[:24]]
    for k in KINDS: P = get(k)(q).astype(float); d = np.array([[(P[j, z] - B[j, z])[I[j]].mean() for z in range(17)] for j in q]).mean(0); f = lambda A: np.array([[(A[j, z] - W.cv2.GaussianBlur(A[j, z].astype(np.float32), (0, 0), 2.))[I[j]].std() for z in range(17)] for j in q]).mean(0); print(f'{k:7s} brighter by layer {np.round(d, 1).tolist()} | fine detail, painted over bare, layers 8-12: {(f(P)[8:13] / f(B)[8:13]).mean():.2f} | px changed outside the outline by 12+ px: {np.mean([(P[j] != B[j])[:, W.sdist(O[j]) > 12].mean() for j in q]):.4f}')
    P = get('blank')(q); print('PASS' if np.array_equal(P, near(q)) else 'FAIL', 'no paint leaves every px as it was'); print('PASS' if np.array_equal(get('family')(q), get('family')(q)) else 'FAIL', 'the same letter comes out twice'); print(f'{K.foot():.0f} MB')
if __name__ == '__main__': dict(real1=cmd_real1, paint2=cmd_paint2, read=cmd_read, test=cmd_test)[sys.argv[1]]()
