""""""
import sys, json; sys.path.insert(0, 'LABS/TUNERS/code'); import numpy as np; from winleak import Leak
J = json.load(open(sys.argv[1])); I = J['window_info']; L = {s: Leak(s) for s in {v['sample'] for v in I.values()}}; k = lambda w: (I[w]['seg'], I[w]['y0'], I[w]['x0'])
def cross(A, B): return max([float(L[s].share(k(w), [k(v) for v in Q if I[v]['sample'] == s])) for P, Q in ((A, B), (B, A)) for w in P for s in [I[w]['sample']] if any(I[v]['sample'] == s for v in Q)])
F = J['folds']; a, b = F['0'], F['1']; R = {'fold 0 | fold 1': cross(a['windows'], b['windows'])}; ok = not set(a['windows']) & set(b['windows']) and len(a['windows']) + len(b['windows']) + len(J['dropped']) == len(I) and not set(J['dropped']) & (set(a['windows']) | set(b['windows']))
for f, q in F.items():
    W = set(q['windows']); R[f'train | inner {f}'] = cross(q['train'], q['inner']); R[f'halves {f}'] = cross(q['half_a'], q['half_b'])
    for x, y in (('train', 'inner'), ('half_a', 'half_b')): ok &= set(q[x]) <= W and set(q[y]) <= W and not set(q[x]) & set(q[y])
S = json.load(open('LABS/first_painters/data/V5_SUPPLY.json')); ok &= all(max(S[w]['DEV'], S[w]['TEST']) < .01 for w in I if w in S); fo = {w: f for f, q in F.items() for w in q['windows']}
bad = [(u, v) for u in fo for v in fo if fo[u] != fo[v] and I[u]['seg'] == I[v]['seg'] and 'fresh' in (I[u]['src'], I[v]['src']) and max(abs(I[u]['y0'] - I[v]['y0']), abs(I[u]['x0'] - I[v]['x0'])) <= 1024]
if len(sys.argv) > 2: T = {w['name'] for w in json.load(open(sys.argv[2]))['windows'] if w['part'] == 'TEST'}; ok &= not T & set(I)
un = {}; [un.setdefault(I[w]['unit'], set()).add(fo[w]) for w in fo if 'unit' in I[w]]; whole = all(len(v) == 1 for v in un.values()); ok &= whole
if len(sys.argv) > 2:
    Q = {w['name']: w for w in json.load(open(sys.argv[2]))['windows']}; ok &= all(set(v['mask']) == set(Q[w]['touch_D1']) | set(Q[w]['touch_listed']) for w, v in I.items() if v['src'] == 'fresh'); R['pool | common TEST'] = max([0] + [float(L[s].share(k(w), [(t['seg'], t['y0'], t['x0']) for t in Q.values() if t['part'] == 'TEST' and t['sample'] == s])) for w in I for s in [I[w]['sample']]] + [float(L[t['sample']].share((t['seg'], t['y0'], t['x0']), [k(w) for w in I if I[w]['sample'] == t['sample']])) for t in Q.values() if t['part'] == 'TEST'])
OB = [(w['seg'], w['y0'], w['x0']) for w in json.load(open('LABS/READERWORK/ds/armd/OPTIONB.json'))['rows']]; sc = lambda o: next(s for s in L if o in L[s].id); ok &= len(OB) == 17
R['pool | 17 extra TEST'] = max([float(L[sc(o)].share(o, [k(w) for w in I if I[w]['sample'] == sc(o)])) for o in OB] + [float(L[s].share(k(w), [o for o in OB if sc(o) == s])) for w in I for s in [I[w]['sample']] if any(sc(o) == s for o in OB)])
A8 = 'LABS/READERWORK/ds'; TE = []
for f in 'AB':
    for q in open(f'{A8}/TEST_WINDOWS_{f}.txt'): n, y, x = q.split(); TE.append((n[3:].rsplit('_W', 1)[0].split('_')[-1][:14], int(y), int(x)))
inn = F['0']['inner'] + F['1']['inner']; both = lambda A, T: max([0.] + [float(L[s].share(k(w), [t for t in T if t in L[s].id])) for w in A for s in [I[w]['sample']] if any(t in L[s].id for t in T)] + [float(L[s].share(t, [k(w) for w in A if I[w]['sample'] == s])) for t in T for s in L if t in L[s].id and any(I[w]['sample'] == s for w in A)])
R['inner | TEST A+B'] = both(inn, TE); R['inner | 17 extra TEST'] = both(inn, OB); R['inner 0 | fold 1'] = cross(F['0']['inner'], F['1']['windows']); R['inner 1 | fold 0'] = cross(F['1']['inner'], F['0']['windows'])
if len(sys.argv) > 2: R['inner | common TEST'] = both(inn, [(t['seg'], t['y0'], t['x0']) for t in Q.values() if t['part'] == 'TEST'])
print('TUNERS units whole in one fold', whole, len(un)); print({n: round(v, 4) for n, v in R.items()}, '| lists consistent', bool(ok), '| fresh / touching pairs across folds', len(bad)); print('TEST_FOLDS_V5', 'PASS' if ok and not bad and max(R.values()) < .01 else 'FAIL')
