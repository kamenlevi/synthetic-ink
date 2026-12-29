"""lab inkphys loop/outline_parts.py: inside round 0's top group, which outline feature differs, and which way? Report-only, no word; the same letters as round 0 (its task files), P4A and P4B, feature files only.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *
NAMES = dict(area='area (px)', stroke_w='stroke width', bbox_h='box height', bbox_w='box width', solidity='convexity', ol_rough='outline length / its smoothed length', ol_corners='share of outline steps that turn', ol_holes='share of holes', ol_ecc='roundness (1 = round)', ol_compact='outline length^2 / area', ol_width_max='widest inner radius')
def tab(R, Z, pr, pz, B):
    o = {}; Wr, Wz = B.W(pr), B.W(pz)
    for j, n in enumerate(NAMES):
        a, b = R[:, j].astype(float), Z[:, j].astype(float); d = ((Wz @ b) / Wz.sum(1) - (Wr @ a) / Wr.sum(1)) / max(float(np.r_[a - a.mean(), b - b.mean()].std()), 1e-9); y = np.r_[np.zeros(len(a)), np.ones(len(b))]; u = wauc(y, np.r_[a, b], np.ones((1, len(y))))[0]; se = d[1:].std(); o[n] = dict(real=round(float(a.mean()), 4), painted=round(float(b.mean()), 4), d=round(float(d[0]), 3), lo=round(float(d[0] - 1.96 * se), 3), hi=round(float(d[0] + 1.96 * se), 3), auc=round(float(max(u, 1 - u)), 3))
    return o
def main(rd, vs, halves):
    D = f'{HERE}/{rd}'; fo = f'{D}/OUTLINE_PARTS_{"_".join(vs)}.json'; os.path.exists(fo) and stop('exists'); out = dict(tag='round 0, no word', code=md5f(os.path.abspath(__file__)))
    for h in halves:
        r = np.load(f'{D}/F_REAL_{h}.npz'); nm = r['names'].tolist(); ix = [nm.index(n) for n in NAMES]; R, pr = r['F_crop'][:, ix], r['place']; B = Boot(np.unique(pr)); T = []; m = np.random.default_rng(8).random(len(R)) < .5; T.append(('CONTROL real - real', tab(R[~m], R[m], pr[~m], pr[m], B)))
        for v in vs: t = next(t for t in json.load(open(f'{D}/TASKS_{h}_{v}.json'))['tasks'] if t['id'] == f'{v}|crop|0'); z = np.load(t['B']); i = np.array(t['ib']); T.append((v, tab(R, z['F_crop'][i][:, ix], pr, z['place'][i], B)))
        for v, t in T: out[f'{h} {v}'] = t; print(f'\n{h} {v}'); [print(f'  {NAMES[n]:36s} real {q["real"]:9.3f}  painted {q["painted"]:9.3f}  diff {q["d"]:+.2f} SD [{q["lo"]:+.2f}, {q["hi"]:+.2f}]  alone {q["auc"]:.3f}') for n, q in sorted(t.items(), key=lambda q: -q[1]['auc'])]
    json.dump(out, open(fo, 'w'), indent=1); print('\n' + fo, md5f(fo))
if __name__ == '__main__': a = sys.argv[1:]; main(a[0], a[1].split(','), a[2].split(',') if len(a) > 2 else ['P4A', 'P4B'])
