"""labels only: match the 1642 scored letters (even places) to lab labels' marks (out/MARKS_P4A.json: centre, distance to the nearest line centre in pitches) and write LETTERS_LG3.json: [index, place, side, area, d]; side 0 line (d < .2), 1 gap (d >= .35), 2 between or no rhythm, -1 odd"""
import sys; sys.path.insert(0, 'LABS/synth/linegap'); from linegap2 import *
MK = B + 'labs/labels/out/MARKS_P4A.json'; M = json.load(open(MK))['marks']; E = json.loads(str(np.load(LT, allow_pickle=False)['letters']))['P4A']; by = {}
for m in M: by.setdefault(m['win'], []).append(m)
O = []; bad = 0; seg = {}
for i, e in enumerate(E):
    if not even(e['place']): O.append([i, e['place'], -1, 0, None]); continue
    h, ww = e['kshape']; k = np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * ww].reshape(h, ww); yy, xx = np.nonzero(k); y, x = e['own'][0] + yy.mean(), e['own'][1] + xx.mean()
    c = [m for m in by.get(e['n'], []) if abs(m['y'] - y) < 1.5 and abs(m['x'] - x) < 1.5 and abs(m['area'] - len(yy)) <= .03 * len(yy)]
    if len(c) != 1 or c[0]['clear']: bad += 1; O.append([i, e['place'], 2, int(k.sum()), None]); continue
    d = c[0]['d']; O.append([i, e['place'], 2 if d is None else 0 if d < .2 else 1 if d >= .35 else 2, int(k.sum()), d]); seg[i] = c[0]['seg']
if __name__ == '__main__':
    g = np.array([o[2] for o in O]); pl = np.array([o[1] for o in O]); print('even letters', int((g >= 0).sum()), 'unmatched', bad, 'no rhythm', sum(o[2] == 2 and o[4] is None for o in O) - bad)
    for k, n in ((0, 'LINE d < .2'), (1, 'GAP d >= .35'), (2, 'between / none')): print(f'{n:16s} letters {int((g == k).sum()):4d} places {len(set(pl[g == k])):3d} median area {np.median([o[3] for o in O if o[2] == k]):.0f}')
    S = [set(), set()]
    for i, s in seg.items():
        if g[i] in (0, 1): S[g[i]].add(s)
    print('segments on lines / in gaps', len(S[0]), len(S[1])); a = [z for z in json.load(open(f'{HERE}/LETTERS_LG2.json'))]; T = np.zeros((4, 3), int)
    for o, z in zip(O, a):
        if o[2] >= 0: T[z[2], o[2]] += 1
    print('my version-2 class (rows: line, strict gap, neither, wider gap) against phase class (line, gap, between)\n', T); json.dump(O, open(f'{HERE}/LETTERS_LG3.json', 'w')); print('LETTERS_LG3.json', md5(f'{HERE}/LETTERS_LG3.json'), 'MARKS_P4A.json', md5(MK))
