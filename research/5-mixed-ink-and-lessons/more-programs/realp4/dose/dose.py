"""dose.py (lab realp4, the test page): readers that learned from 0, 45 and 180 windows of real Paris 4 letters (PUB, PUBQ, PUBR: one recipe, nested stock), and AR / A40 / A10 beside, on the 57 windows of 0814 that lab reader0211 has scored. Its own run.py and score.py are imported unchanged, never edited; its maps are read only, mine go to my folder.
"""
import os, sys, json, glob, hashlib, time
R = 'LABS/reader0211'; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R)
import numpy as np, fixes as X, run as U, score as Z
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); PO = U.PO; PINS = {'run.py': None, 'score.py': None, 'fixes.py': None}
JOB = {'PUB': ('mix-0b-{}/out/T3__MB__0B__s{}', {511: ('a', '01eca415'), 512: ('a', 'c592574b'), 513: ('b', '6bae9845')}), 'PUBQ': ('p4-pubq-{}/out/T3__PUBQ__0B__s{}', {511: (511, '7906f00d'), 512: (512, '8a4dc627'), 513: (513, 'befd57c8')}),
       'PUBR': ('p4-pubr-{}/out/T3__PUBR__0B__s{}', {511: (511, '7c2c71cf'), 512: (512, '4dac145f'), 513: ('513d', '043a9acf')}), 'AR': ('r2-ar-{}/out/T3__R2AR__0B__s{}', {511: (511, '45f512f4'), 512: (512, '3bec8e6a'), 513: (513, '1c6d6d26')}),
       'A40': ('r2-a40-{}/out/T3__R2A40__0B__s{}', {511: (511, '92b2a5a7'), 512: (512, 'f143bd82'), 513: (513, '2c24e9f5')}), 'A10': ('r2-a10-{}/out/T3__R2A10__0B__s{}', {511: (511, 'ea7f1c96'), 512: (512, '0d237929')})}
WINS = {'PUB': 0, 'PUBQ': 45, 'PUBR': 180}; LADDER = ('PUB', 'PUBQ', 'PUBR')
def path(a, s): f, q = JOB[a]; j, m = q[s]; return f'{PO}/{f.format(j, s)}.pt', m
def mapdir(a, s, d='f'): p = f'{R}/out/maps/base__{a}_{s}__{d}'; return p if os.path.isdir(p) and len(glob.glob(p + '/*.npy')) >= 57 else f'{H}/maps/{a}_{s}'
def todo(): return [(a, s) for a in ('PUBQ', 'PUB', 'PUBR', 'AR', 'A40', 'A10') for s in JOB[a][1] if not mapdir(a, s).startswith(R)]
def cmd_plan():
    L, _ = U.windows(); n = [w for w in L if L[w]['scroll'] == '0814']; print(len(n), 'windows of 0814,', len({L[w]['place'] for w in n}), 'places')
    for a in JOB:
        for s in JOB[a][1]: p, m = path(a, s); print(a, s, 'weights', 'ok' if os.path.exists(p) and md5(p).startswith(m) else 'WRONG', '| map', 'there' if mapdir(a, s).startswith(R) else 'to make')
    print('to make:', len(todo()), 'readers x', len(n), 'windows')
def cmd_maps(name, dev):
    a, s = name.split('_'); p, m = path(a, int(s)); md5(p).startswith(m) or sys.exit('REFUSED: weights'); L, _ = U.listed(); need_go(); E = U.env(); Y, A, px, a2, torch = E; net = px.build_net(a2.NETS['HS']); net.load_state_dict(torch.load(p, map_location='cpu')); net = net.eval().to(dev); o = f'{H}/maps/{name}'; os.makedirs(o, exist_ok=True); D = U.data(E, L, 1); t = time.time()
    use = sorted(w for w in L if L[w]['scroll'] == '0814')
    for w in use:
        f = f'{o}/{w}.npy'
        if os.path.exists(f): continue
        y = px.smooth(px.infer(net, U.z_of(D, w, px), (0., 1.), dev)).astype(np.float16); np.save(f + '.tmp.npy', y); os.replace(f + '.tmp.npy', f)
    print('DONE', name, len(use), round(time.time() - t), 's', flush=True)
def need_go(f=None):
    """GO_DOSE.txt holds the judge's and the judge-2x's lines, copied unchanged from the log; both must name this file's md5"""
    t = open(f or f'{H}/GO_DOSE.txt').read() if os.path.exists(f or f'{H}/GO_DOSE.txt') else ''; m = md5(os.path.abspath(__file__)); L = t.splitlines()
    any('[the judge]' in l and 'DOSE0814 MAY BE READ' in l and m in l for l in L) and any('[the checker' in l and 'PASS' in l and 'HOLD' not in l and m in l for l in L) or sys.exit("REFUSED: the judge's line 'DOSE0814 MAY BE READ' or the checker's PASS with this md5 is missing")
def table(auc, place, seg):
    """auc: arm -> seeds x windows. -> the numbers of the rule"""
    K = sorted(set(place)); pl = {a: np.mean([Z.pm(v, place, K) for v in q], 0) for a, q in auc.items()}; sg = np.array([seg[place.index(k)] for k in K]); J = dict(places=len(K), auc={a: Z.ci(v, .95) for a, v in pl.items()}, seeds={a: [float(Z.pm(v, place, K).mean()) for v in q] for a, q in auc.items()}, gain={a: Z.ci(pl[a] - pl['PUB'], .95) for a in pl if a != 'PUB'})
    i = Z.draw(len(K)); rs = np.random.default_rng(860011); ns = {a: len(q) for a, q in auc.items()}; per = {a: np.array([Z.pm(v, place, K) for v in q]) for a, q in auc.items()}
    B = {a: np.array([per[a][rs.integers(0, ns[a], ns[a])][:, r].mean() for r in i]) for a in LADDER}                       # places and starts redrawn together
    q1, q2, top = B['PUBQ'] - B['PUB'], B['PUBR'] - B['PUBQ'], B['PUBR']; pc = lambda x: [float(np.mean(x)), *map(float, np.percentile(x, [2.5, 97.5]))]; J['step_quarter'], J['step_rest'] = pc(q1), pc(q2)
    J['per_doubling'] = pc(q2 / 2); J['drop_segment'] = {s: float((pl['PUBR'] - pl['PUBQ'])[sg != s].mean()) for s in sorted(set(sg))}
    J['forecast'] = {}
    for M in (8, 16, 32, 64, 128):                                                                     # M = letters or windows as a multiple of PUBR's 180
        d = np.log2(M); J['forecast'][M] = dict(straight=pc(top + q2 / 2 * d), slowing=pc(top + q2 / 2 * (1 - .75 ** d) * 3), flat=pc(top))            # straight: every doubling as good as the last two; slowing: each doubling gives 3/4 of the one before, starting with 3/4 of today's
    J['word'] = 'STILL CLIMBS ON 0814' if J['step_rest'][1] > 0 and min(J['drop_segment'].values()) > 0 else 'FALLS' if J['step_rest'][2] < 0 else 'NOT SHOWN'; return J
def cmd_read():
    need_go(); os.path.exists(f'{H}/DOSE.json') and sys.exit('REFUSED: read already'); L, _ = U.listed(); E = U.env(); D = U.data(E, L, 1); T = {}
    for w in sorted(w for w in L if L[w]['scroll'] == '0814'):
        ink, bare = X.truth(np.asarray(D.T(w)), np.asarray(D.P(w)))
        if ink.sum() >= 500 and bare.sum() >= 5000: T[w] = ink, bare
    W = sorted(T); auc = {a: [[X.auc(np.load(f'{mapdir(a, s)}/{w}.npy').astype(np.float32), *T[w]) for w in W] for s in q[1]] for a, q in JOB.items()}
    J = table({a: np.array(v) for a, v in auc.items()}, [L[w]['place'] for w in W], [L[w]['seg'] for w in W]); J['windows'] = len(W); J['code'] = md5(os.path.abspath(__file__)); old = json.load(open(f'{R}/out/SCORES.json'))['untouched']; J['check_against_SCORES'] = {a: float(np.mean(J['seeds'][a][:2]) - old[a]['0814']['f'][0]) for a in ('PUB', 'PUBR')}
    max(map(abs, J['check_against_SCORES'].values())) < 1e-4 or sys.exit(f"REFUSED: the two known readers come out different {J['check_against_SCORES']}"); json.dump(J, open(f'{H}/DOSE.json', 'x'), indent=1); print(json.dumps(J, indent=1))
def cmd_selftest():
    ok = {}; g = np.random.default_rng(5); n = 57; place = [str(i % 39) for i in range(n)]; seg = [str(int(p) % 7) for p in place]; b = g.normal(.65, .08, n)
    mk = lambda gains, sd=.01: {a: np.array([b + d + g.normal(0, .01) * 0 + g.normal(0, sd, n) for _ in range(3 if a != 'A10' else 2)]) for a, d in gains.items()}; base = dict(PUB=0, A10=0, A40=0, AR=.05)
    J = table(mk(dict(base, PUBQ=.02, PUBR=.05)), place, seg); ok['a planted climb is found'] = J['word'] == 'STILL CLIMBS ON 0814' and abs(J['step_rest'][0] - .03) < .01 and J['forecast'][32]['straight'][0] > J['forecast'][32]['slowing'][0] > J['forecast'][32]['flat'][0]
    k = [table(mk(dict(base, PUBQ=.02, PUBR=.02)), place, seg)['word'] for _ in range(60)]; ok[f'no climb is called a climb in {k.count("STILL CLIMBS ON 0814")} of 60 (aim 2)'] = k.count('STILL CLIMBS ON 0814') <= 5
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        m = md5(os.path.abspath(__file__)); f = f'{t}/g'; e, p = f'2026 [the judge] -> LAB: DOSE0814 MAY BE READ {m}', f'2026 [the checker] -> LAB: PASS {m}'
        def go(*l):
            open(f, 'w').write('\n'.join(l))
            try: need_go(f); return True
            except SystemExit: return False
        ok['lock'] = go(e, p) and not go(e) and not go(p) and not go(e, p.replace('PASS', 'HOLD, no PASS')) and not go(e.replace(m, 'x'), p)
    for a, c in ok.items(): print('PASS' if c else 'FAIL', a)
    sys.exit(0 if all(ok.values()) else 1)
if __name__ == '__main__': dict(plan=cmd_plan, maps=cmd_maps, read=cmd_read, selftest=cmd_selftest)[sys.argv[1]](*sys.argv[2:])
