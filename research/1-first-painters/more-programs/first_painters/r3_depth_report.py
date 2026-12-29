"""REPORT-ONLY: R3 depth of maximum twice, from the profiles r3_v2.py (ac4926b4) stores per stroke: (a) all 23 render layers (= r3_v2's own number, reproduced), (b) render layers 3..19 only
"""
import sys, json, hashlib
import numpy as np; from scipy import stats
R = json.load(open(sys.argv[1])); rs, ms, ss = R['real_strokes'], R['mix_strokes'], R['original_strong_only']['synth_strokes']; sub = [ms[i] for i in R['matching']['matched_idx']]
def depth(p, lo, hi):
    q = p[lo:hi]; l = int(np.argmax(q)); x = float(l)
    if 0 < l < len(q) - 1:
        d = q[l - 1] - 2 * q[l] + q[l + 1]
        if d < 0: x = l + .5 * (q[l - 1] - q[l + 1]) / d
    return x + lo - 11
assert all(len(r['prof']) == 23 for r in rs + ms + ss); gap = max(abs(depth(r['prof'], 0, 23) - r['depth']) for r in rs + ms + ss); out = {}
for n, (lo, hi) in dict(all_23_layers=(0, 23), layers_3_19_public_6_22=(3, 20)).items():
    a = [depth(r['prof'], lo, hi) for r in rs]; out[n] = {}
    for k, S in (('merged_rule_matched_subsample', sub), ('strong_only', ss)):
        b = [depth(r['prof'], lo, hi) for r in S]; t = stats.ks_2samp(a, b); out[n][k] = dict(n_real=len(a), n_syn=len(b), real_q25_50_75=np.percentile(a, [25, 50, 75]).tolist(), syn_q25_50_75=np.percentile(b, [25, 50, 75]).tolist(), D=float(t.statistic), p=float(t.pvalue))
out['share_with_maximum_outside_3_19'] = {k: float(np.mean([not 3 <= int(np.argmax(r['prof'])) < 20 for r in S])) for k, S in (('real', rs), ('matched', sub), ('strong', ss))}
json.dump(dict(doc=__doc__, status='REPORT-ONLY', input_md5=hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest(), max_gap_to_r3_v2_depth=gap, depth=out), open(sys.argv[2], 'w'), indent=1); print('max gap to the stored depth', gap); print(json.dumps(out, indent=1) if '--print' in sys.argv else 'written')
