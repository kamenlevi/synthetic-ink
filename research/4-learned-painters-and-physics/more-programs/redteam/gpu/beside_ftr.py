"""beside_ftr.py: the test page, two prints beside the loss test's one reading. read_ftr.gaps b2acc498 unchanged, on part of the letters; no training, no scoring, no word. Both need the filed reading READ_FTR.json first.
  split GO READ_FTR.json OUT S511 S512 S513              the three gaps by teacher strength 128-160 / 160-184 / 184-208 (the judge's bins, 22:43:48 (a)), from the saved scores
  clear GO READ_FTR.json LIST.json OUT C511 C512 C513    the three gaps on the clear letters (the painter lab's list and scorer, clear2.py); prints whether TWIN - BASE is above 0 there (point value)
  selftest"""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_ftr as R, numpy as np
F, Q = R.F, R.Q; ME = os.path.abspath(__file__); Q.md5f(R.__file__) == 'b2acc498560d4b99657d5a1438a73c0c' or Q.stop('read_ftr.py'); ARMS = ('BASE', 'TWIN', 'NONE', 'PUB'); BINS = ((128, 160), (160, 184), (184, 208)); LST, LMD = 'LABS/first_painters/loop/ft/clear/CLEAR_P4A.npz', '5d36e38490cd845c39e9e0e8e345dbaf'
def lock(go, filed, out, phrase, *md5s):
    t = open(go).read() if os.path.exists(go) else ''; '[the judge]' in t and phrase in t and all(m in t for m in (Q.md5f(ME), '3b23fa1a') + md5s) or Q.stop(f"no line of the judge's with '{phrase}', this file's md5, (114) and {md5s}"); os.path.exists(filed) or Q.stop('the filed reading comes first'); os.path.exists(out + '.json') and Q.stop('read once already')
def arms(fs):
    X = [F.load(f, 'P4A') for f in fs]; [x[2] for x in X] == list(F.BBS) or Q.stop('the three starts'); all((x[1] == X[0][1]).all() for x in X) or Q.stop('other letters'); return {a: np.stack([x[0][f'DVA4.{a}_p{s}_b{s}'] for x, s in zip(X, F.BBS)]) for a in ARMS}, X[0][1]
def parts(S, pl, t):
    K = [(t >= a) & (t < b) for a, b in BINS]; (sum(k.astype(int) for k in K) == 1).all() or Q.stop('a letter outside the bins'); return {f'{a}-{b}': dict(letters=int(k.sum()), places=len(set(pl[k])), gaps=R.gaps({x: v[:, k] for x, v in S.items()}, pl[k])) for (a, b), k in zip(BINS, K)}
def show(tag, J, n, p): return [f"{tag} ({n} letters, {p} places) {k}: {v['gap']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}], starts {' / '.join(f'{x:+.4f}' for x in v['each'])}" + ('' if v['lo'] > 0 or v['hi'] < 0 else ', NOT SHOWN (too few starts)') for k, v in J.items()]
def put(out, L, J): print('\n'.join(L)); open(out + '.log', 'w').write('\n'.join(L) + '\n'); json.dump(dict(J, code=Q.md5f(ME)), open(out + '.json', 'x'), indent=1)
def split(go, filed, out, *fs):
    lock(go, filed, out, 'LOSS TEST SPLIT MAY BE READ'); Q.md5f(LST) == LMD or Q.stop('letter list'); z = np.load(LST, allow_pickle=False); S, pl = arms(fs); len(pl) == len(z['place']) and (pl == z['place']).all() or Q.stop('other letters'); J = parts(S, pl, z['t']); put(out, [x for b, j in J.items() for x in show(f'BESIDE, no word, teacher {b}', j['gaps'], j['letters'], j['places'])], J)
def clear(go, filed, lst, out, *fs):
    lock(go, filed, out, 'LOSS TEST CLEAR LETTERS MAY BE READ', Q.md5f(lst)); q = np.array([e['place'] for e in json.load(open(lst))['letters']]); S, pl = arms(fs); len(pl) == len(q) and (pl == q).all() or Q.stop('other letters'); J = R.gaps(S, pl); g = J['TWIN - BASE']['gap']; put(out, show('BESIDE, no word, CLEAR letters', J, len(pl), len(set(pl))) + [f"A1 point 2, TWIN - BASE above 0 on clear letters (point value): {'YES' if g > 0 else 'NO'}"], J)
def selftest():
    r = np.random.default_rng(0); pl = np.array([f'p{i // 10}' for i in range(800)]); t = r.choice([140., 170., 200.], 800); w = lambda g: np.stack([g + r.normal(0, .002) + r.normal(0, .02, 800) for _ in range(3)]); S = {a: w(.05 * (t > 184) if a == 'TWIN' else np.zeros(800)) for a in ARMS}; J = parts(S, pl, t); G = [j['gaps']['TWIN - BASE']['gap'] for j in J.values()]
    ok = [abs(G[2] - .05) < .01, abs(G[0]) < .01, abs(G[1]) < .01, sum(j['letters'] for j in J.values()) == 800]; T = [x for b, j in J.items() for x in show(b, j['gaps'], j['letters'], j['places'])]; ok.append(sum('NOT SHOWN' in x for x in T) >= 6 and 'NOT SHOWN' not in T[6])
    for a in (('split', '/none', '/none', '/none'), ('clear', '/none', '/none', LST, '/none')):
        p = os.fork()
        if p == 0: sys.stdout = open(os.devnull, 'w'); globals()[a[0]](*a[1:]); os._exit(0)
        ok.append(os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) != 0)
    print('BESIDE SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(x) for x in ok]); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else dict(split=split, clear=clear)[sys.argv[1]](*sys.argv[2:])
