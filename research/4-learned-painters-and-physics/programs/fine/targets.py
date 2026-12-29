"""lab fine targets.py: TARGETS.tsv. One row per property, layer group and side: real's band (letter - near bare, places redrawn), today's paints in the same units, gap, rank.
"""
import sys, json, os; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; O, PX = R.O, R.PX
def paint(name):
    z = np.load(f'{O}/S_{name}_0.npz'); Z = {k: np.concatenate([z[k][:, :1]] + [z[k][:, 1:2]] * 3, 1) if z[k].ndim > 1 else z[k] for k in z.files}; P = R.props(Z); B = R.Boot(z['place']); return {k: B(v[:, 0] - v[:, 1]) for k, v in P.items()}
def main():
    D = {'A': paint('dva4A'), 'B': paint('dva4B')}; L1 = paint('L1'); rows = json.load(open(f'{O}/{PX}_ROWS.json')); out = []
    for r in rows:
        k = (r['row'], r['layers'])
        for s in 'AB': q, d = r[s], D[s][k]; td = r[f'today_{s}'][0]; gap = q[0] - td; out.append([*k, s, *q[:3], td, d[0], L1[k][0], gap, abs(gap) / max(r['spot_sd'], 1e-9), 'yes' if q[1] <= td <= q[2] else 'NO', 'SHOWN' if r['shown'] else 'not shown', r['pooled'][3]])
    out.sort(key=lambda o: (o[12] != 'SHOWN', -o[10])); f = lambda v: f'{v:+.4f}' if isinstance(v, float) else str(v)
    p = f'{os.path.dirname(O)}/TARGETS.tsv' if PX == 'C' else f'{O}/{PX}_TARGETS.tsv'; open(p, 'w').write('rank\tproperty\tlayers\tside\treal\treal_lo\treal_hi\ttodays_rule_SAME_outlines\tDVA4_other_outlines\tL1_other_outlines\tgap_real_minus_todays_rule\tgap_in_bare_spot_sd\ttodays_rule_inside_real_band\treal_effect\tpooled_z\n' + ''.join('\t'.join([str(i + 1)] + [f(v) for v in o]) + '\n' for i, o in enumerate(out))); print(p, len(out), 'rows, SHOWN', sum(o[12] == 'SHOWN' for o in out), 'todays rule outside real band', sum(o[11] == 'NO' for o in out)); print(open(p).read()[:3500])
if __name__ == '__main__': main()
