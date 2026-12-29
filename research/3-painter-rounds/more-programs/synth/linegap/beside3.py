"""lab synth beside3.py: the judge's condition (b) of 23:02:01, no word on any line.

       strict GOFILE after linegap3.py's read only: the same table for version 2's STRICT gap letters (39) against its line letters; same guards and pins, once"""
import sys, os; sys.path.insert(0, 'LABS/synth/linegap'); from linegap3 import *
Z, Y = (json.load(open(f'{HERE}/LETTERS_LG{v}.json')) for v in (3, 2)); LAB = B + 'labs/labels/out/MARKS_P4A.json'
def near():
    M = json.load(open(LAB))['marks']; by = {}
    for m in M: by.setdefault(m['place'], []).append(m)
    C = {}
    for z, y in zip(Z, Y):
        if z[2] < 0 or z[4] is None: continue
        c = [m for m in by[z[1]] if not m['clear'] and m['d'] is not None and m['d'] == z[4] and abs(m['area'] - z[3]) <= .03 * z[3]]; len(c) == 1 or stop(f'letter {z[0]}: {len(c)} marks')
        for n in ([('rhythm line', 'rhythm gap', None)[z[2]]] + [{0: 'version 2 line', 1: 'version 2 strict gap', 3: 'version 2 wider gap'}.get(y[2])]):
            if n: C.setdefault(n, []).append(c[0]['dc'] <= 40)
    for n, v in sorted(C.items()): print(f'{n:22s} letters {len(v):4d}  clear ink within 40 px of the outline: {np.mean(v):.3f}')
def strict(go):
    t = open(go).read(); 'LINEGAP3 MAY BE READ' in t and md5(f'{HERE}/linegap3.py') in t and md5(f'{HERE}/FILED_LINEGAP3.md') in t or stop('no line of the judge with these md5s'); os.path.exists(f'{HERE}/READ_LINEGAP3.json') or stop('the main read comes first'); os.path.exists(f'{HERE}/READ_STRICT3.json') and stop('read once already')
    for f, h in json.load(open(f'{HERE}/PINS3.json')).items(): md5(f) == h or stop(f'{f} differs from its pin')
    k = np.array([y[0] for y in Y if y[2] in (0, 1)]); g = np.array([Y[i][2] for i in k]); pl = np.array([Y[i][1] for i in k]); L, N = {}, {}
    for a, f in PARTS.items():
        L[a], N[a] = [], []
        for s in SEEDS: S = list(json.loads(str(np.load(f'{T3}/{f % s}')['S'])).values())[0]; len(S) == 1642 or stop('letter count'); L[a].append([S[i][0] for i in k]); N[a].append([S[i][1] for i in k])
        L[a], N[a] = np.array(L[a], float), np.array(N[a], float)
    D = {a: L[a] - N[a] for a in L}; ok = np.isfinite(np.stack(list(D.values()))).all((0, 1)); O = lines({a: v[:, ok] for a, v in D.items()}, g[ok], pl[ok]); O['word'] = 'none (beside)'; O.update(beside({a: v[:, ok] for a, v in L.items()}, {a: v[:, ok] for a, v in N.items()}, g[ok], pl[ok]))
    print('== STRICT gaps of version 2: beside, NO word | line / gap letters', int((g[ok] == 0).sum()), int((g[ok] == 1).sum())); show(O); json.dump(O, open(f'{HERE}/READ_STRICT3.json', 'w'), indent=1)
if __name__ == '__main__': near() if sys.argv[1] == 'near' else strict(sys.argv[2]) if sys.argv[1] == 'strict' else stop('usage')
