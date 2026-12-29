"""Planted-blank-twin gate v2. RULE (the judge fc857ea7 (5d) one-sided, 'unpaired' form; the checker 10:31 for cgen's twin_eval_v2), per bin, replacing the two-sided rule of code/frozen/twin_eval.py (64fd6c0a):
PASS = >= 40 SCORED twin crops (crops the deciding pass's probe gave a score) AND pooled AUC(twin vs blank, out-of-fold argus3 probe; NOT folded) <= .58 AND the lower bound of the 95 % segment-block CI <= .50; < 40 scored crops or no CI = UNEVALUABLE (not a pass);
an AUC below .42 is reported, not failed. CHO report-only. Faint and mid are read from the aligned pass (the judge 8492979d). STRONG (the judge (11) d17e1a67) must pass on BOTH the purged and the unpurged LOO-group pass, each with >= 40 scored twin crops; it is
'UNEVALUABLE = NOT PASSED' if the probe's real-vs-blank AUC under the purge is < .85, either pass scores < 40 twin crops or has no CI, no real crop is scored, or > 10 % of the strong twin crops are unscored under the purge. If only the
unpurged read fails, the RESULT says so. A non-dry judge output made with --folds-json but without --purge-source is refused. All three passes are printed, also on their common scored subset.
Integrity: - the configs may differ only in bank / bank_index_md5 / content (family = 'ink', twin = 'blank'); the folds file md5 must be the round's; judges are obs_v5f / obs_twin_v5f;
 - pair lock: the twin run must have replayed PLACEMENTS.json, recorded with the family config; every placement that was not replayed is listed; place 0 must be the round's own accepted ink crops.
"""
import sys, json, hashlib, os
a = [x for x in sys.argv[1:] if x != '--dry-mechanics']; DRY = len(a) < len(sys.argv) - 1; assert len(a) == 6, __doc__; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
T, R, CT, CF, PL = (json.load(open(p)) for p in a[:5]); drop = ('bank', 'bank_index_md5', 'content')
assert {k: v for k, v in CT.items() if k not in drop} == {k: v for k, v in CF.items() if k not in drop}, 'configs differ beyond the bank / content'
if 'content' in CT or 'content' in CF: assert (CF.get('content'), CT.get('content')) == ('ink', 'blank'), 'family must be ink, twin blank'
else: assert CT['bank_index_md5'] != CF['bank_index_md5'], 'nothing differs: not a twin'
pt, pr, H = T['provenance'], R['provenance'], PL['head']; assert pt['split_tag'] == pr['split_tag'] and pt['windows'] == pr['windows'] and pt['dry'] == pr['dry'] == H['dry'] == DRY
assert pt['gen_py_md5'] == pr['gen_py_md5'] == H['gen_py_md5'] and pt['sig_md5'] == pr['sig_md5'] == H['sig_md5'], 'generator / signature'
assert pt['bank_index_md5'] == CT['bank_index_md5'] and pr['bank_index_md5'] == PL['bank_index_md5'] == CF['bank_index_md5'], 'bank'
assert pt['config_file_md5'] == m5(a[2]) and pr['config_file_md5'] == m5(a[3]) and PL['config_md5'] == pr['shipping_config_md5'], 'config files / placements config'
assert pt.get('folds_json_md5') and pt['folds_json_md5'] == pr.get('folds_json_md5') == H['folds_json_md5'] and pt['folds'] == pr['folds'], 'folds'
ct, cr = T['crop_set'], R['crop_set']; assert ct['blank_centre_md5'] == cr['blank_centre_md5'], 'blank sets differ'; assert ct['counts']['real'] == cr['counts']['real']
K = T.get('pair_lock'); assert K and K['placements_md5'] == m5(a[4]) and K['n_placements'] == len(PL['placements']), 'twin run did not replay this placements file'
def side(O, p):
    f = os.path.join(os.path.dirname(os.path.abspath(p)), O['percrop_cues']['file']); assert m5(f) == O['percrop_cues']['md5'], 'sidecar'; return [r for r in json.load(open(f))['rows'] if r['kind'] == 'synth']
key = lambda win, u, v, c: (win, int(u), int(v), *map(int, c)); P0 = {key(p['win'], p['unit'], p['planted_unit'], c[:3]) for p in PL['placements'] if p['place'] == 0 for c in p['crops']}
R0 = {key(r['win'], r['uid'].split('|')[2], r['uid'].split('|')[3], (r['ci'], r['cy'], r['cx'])) for r in side(R, a[1])}; assert P0 == R0, ('place 0 is not the round\'s accepted ink set', len(P0), len(R0))
assert T['passes']['decides'] == R['passes']['decides'] and R['passes']['decides']['strong'] in ('loo_purged', 'loo_group') and R['passes']['decides']['faint'] == R['passes']['decides']['mid'] == 'aligned', 'deciding passes'
assert T['passes']['purge_source'] == R['passes']['purge_source'], 'only one of the runs used --purge-source'
PUR = T['passes']['purge_source']; assert DRY or PUR, 'REFUSED: judged with --folds-json but without --purge-source (the judge the test rulese1a67)'; PN = [p for p in ('aligned', 'loo_group', 'loo_purged') if p in T['passes']]; DEC = {'faint': 'aligned', 'mid': 'aligned', 'strong': 'loo_purged' if PUR else 'loo_group'}
for O in (T, R):
    for o in ('argus3_probe', 'cho'):
        for st in ('faint', 'mid', 'strong'): assert O['observers'][o][st] == O['passes'][DEC[st]]['observers'][o][st], 'deciding read is not the ruled pass'
bad = {(q['win'], q['unit'], q['try_']) for q in K['not_replayed']}; E = {key(p['win'], p['unit'], p['planted_unit'], c[:3]) + (p['place'],) for p in PL['placements'] if (p['win'], p['unit'], p['try_']) not in bad for c in p['crops']}
G = {key(r['win'], r['uid'].split('|')[2], r['uid'].split('|')[4], (r['ci'], r['cy'], r['cx'])) + (int(r['uid'].split('|')[3][1:]),) for r in side(T, a[0])}; assert E == G, 'twin crops are not the placements file\'s crops'
pair = dict(n_placements=K['n_placements'], n_replayed=K['n_replayed'], not_replayed=K['not_replayed'], complete=not K['not_replayed'], first_crop_b_REPORT_ONLY=K['first_crop_b_REPORT_ONLY'], place0_equals_round=True, n_round_ink_crops=len(R0), n_twin_crops=len(G)); out = {}
print('PAIR LOCK', json.dumps(pair))
for st in ('faint', 'mid', 'strong'):
    r = {}
    for ps in PN:
        for o in ('argus3_probe', 'cho'): assert T['passes'][ps]['observers'][o][st]['pc_auc'] == R['passes'][ps]['observers'][o][st]['pc_auc'], (ps, o, st, 'PC differs from the round')
    for o in ('argus3_probe', 'cho'):
        x_, y_ = T['observers'][o][st], R['observers'][o][st]; assert x_['pc_auc'] == y_['pc_auc'] or abs(x_['pc_auc'] - y_['pc_auc']) < 1e-9, (o, st, 'PC differs from the round')
        x, c = x_['syn_vs_blank_auc'], x_['syn_vs_blank_ci95']
        r[o] = dict(pc=x_['pc_auc'], twin_vs_blank=x, ci95=c, round_ink_vs_blank=y_['syn_vs_blank_auc'], round_ink_ci95=y_['syn_vs_blank_ci95'])
    n_all = ct['counts']['synth'][st]; p = r['argus3_probe']; sc = {ps: T['passes'][ps]['n_scored']['argus3_probe']['pc'] for ps in PN}; n = sc[DEC[st]]['synth'][st]; assert n <= n_all
    if DRY: out[st] = dict(n_twin_crops=n_all, n_twin_crops_scored=n, scored_per_pass={ps: sc[ps]['synth'][st] for ps in PN}); print(st, 'DRY mechanics, no score; twin crops', n_all, 'scored', {ps: sc[ps]['synth'][st] for ps in PN}); continue
    def rule(ps):
        q = T['passes'][ps]['observers']['argus3_probe'][st]; x, c = q['syn_vs_blank_auc'], q['syn_vs_blank_ci95']
        return 'UNEVALUABLE' if sc[ps]['synth'][st] < 40 or x is None or not c else ('PASS' if x <= .58 and c['lo'] <= .5 else 'FAIL')
    V = {ps: rule(ps) for ps in PN}; v = V[DEC[st]]; why, note = [], None
    if st == 'strong':
        pc = T['passes']['loo_purged']['observers']['argus3_probe'][st]['pc_auc']
        if pc is None or pc < .85: why.append(f'positive control {pc} < .85 under the purge')
        why += [f'{ps}: {sc[ps]["synth"][st]} scored twin crops (< 40) or no CI' for ps in ('loo_purged', 'loo_group') if V[ps] == 'UNEVALUABLE']
        if not sc['loo_purged']['real'][st] or not sc['loo_purged']['blank'][st]: why.append('no scored real or blank crop under the purge')
        if n_all - n > .10 * n_all: why.append(f'{n_all - n} of {n_all} twin crops unscored under the purge (> 10 %)')
        v = 'UNEVALUABLE = NOT PASSED' if why else ('PASS' if V['loo_purged'] == V['loo_group'] == 'PASS' else 'FAIL')
        if V['loo_purged'] == 'PASS' and V['loo_group'] == 'FAIL': note = 'only the unpurged read fails: the twins are detectable by letter shapes the probe saw in training'
    all3 = {ps: dict(T['passes'][ps]['observers']['argus3_probe'][st], verdict_of_this_read=V[ps], n_scored=sc[ps]['synth'][st]) for ps in PN}; low = p['twin_vs_blank'] is not None and p['twin_vs_blank'] < .42; cm = T['passes']['common_scored_subset']['argus3_probe|pc'][st]
    out[st] = dict(verdict=v, read_from='loo_purged AND loo_group' if st == 'strong' else 'aligned', unevaluable_why=why, note=note, reads_less_like_ink_than_blank_REPORT_ONLY=low, passes={ps: {k: q[k] for k in ('syn_vs_blank_auc', 'syn_vs_blank_ci95', 'pc_auc', 'verdict_of_this_read', 'n_scored')} for ps, q in all3.items()},
                   common_scored_subset=cm, n_twin_crops=n_all, n_twin_crops_scored=n, n_twin_units=ct['unit_counts']['synth'][st], **r)
    print(st, v, why or '', note or '', '| twin crops', n_all, 'scored', n, '| probe', p['twin_vs_blank'], p['ci95'], '| cho', r['cho']['twin_vs_blank'], r['cho']['ci95'], '| below .42 (reported, not failed)' if low else '', '| passes', {ps: (q['syn_vs_blank_auc'], V[ps]) for ps, q in all3.items()}, '| common subset', cm['syn_vs_blank'])
json.dump(dict(doc=__doc__, status='DRY - NOT A RESULT' if DRY else 'RESULT', inputs={p: m5(p) for p in a[:5]}, pair_lock=pair, bins=out), open(a[5], 'w'), indent=1)
