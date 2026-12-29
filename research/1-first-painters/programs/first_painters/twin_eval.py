"""
PASS per bin: >= 40 twin crops AND auc_sym(twin vs blank, out-of-fold argus3 probe) <= .58 AND the 95 % segment-block CI contains .50.
< 40 crops or no CI = UNEVALUABLE (not a pass). CHO is report-only. Integrity: real crops, blanks, split and PC equal the round's own R1 OUT;
twin config = family config except bank / bank_index_md5."""
import sys, json, hashlib
T, R, CT, CF = (json.load(open(p)) for p in sys.argv[1:5]); drop = ('bank', 'bank_index_md5')
assert {k: v for k, v in CT.items() if k not in drop} == {k: v for k, v in CF.items() if k not in drop}, 'configs differ beyond the bank'
pt, pr = T['provenance'], R['provenance']; assert pt['split_tag'] == pr['split_tag'] and pt['windows'] == pr['windows'] and not pt['dry']
assert pt['gen_py_md5'] == pr['gen_py_md5'] and pt['sig_md5'] == pr['sig_md5'], 'generator / signature'
assert pt['bank_index_md5'] == CT['bank_index_md5'] and pr['bank_index_md5'] == CF['bank_index_md5'], 'bank'
ct, cr = T['crop_set'], R['crop_set']; assert ct['blank_centre_md5'] == cr['blank_centre_md5'], 'blank sets differ'
assert ct['counts']['real'] == cr['counts']['real']; out = {}
for st in ('faint', 'mid', 'strong'):
    r = {}
    for o in ('argus3_probe', 'cho'):
        a, b = T['observers'][o][st], R['observers'][o][st]; assert abs(a['pc_auc'] - b['pc_auc']) < 1e-9, (o, st, 'PC differs from the round')
        x, c = a['syn_vs_blank_auc'], a['syn_vs_blank_ci95']
        r[o] = dict(pc=a['pc_auc'], twin_vs_blank=x, auc_sym=None if x is None else max(x, 1 - x), ci95=c, round_ink_vs_blank=b['syn_vs_blank_auc'], round_ink_ci95=b['syn_vs_blank_ci95'])
    n = ct['counts']['synth'][st]; p = r['argus3_probe']
    v = 'UNEVALUABLE' if n < 40 or p['auc_sym'] is None or not p['ci95'] else ('PASS' if p['auc_sym'] <= .58 and p['ci95']['lo'] <= .5 <= p['ci95']['hi'] else 'FAIL')
    out[st] = dict(verdict=v, n_twin_crops=n, n_twin_units=ct['unit_counts']['synth'][st], **r)
    print(st, v, 'n', n, '| probe', round(p['twin_vs_blank'], 3), p['ci95'], '| cho', r['cho']['twin_vs_blank'], r['cho']['ci95'])
json.dump(dict(doc=__doc__, inputs={p: hashlib.md5(open(p, 'rb').read()).hexdigest() for p in sys.argv[1:5]}, bins=out), open(sys.argv[5], 'w'), indent=1)
