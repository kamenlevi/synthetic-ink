""""""
import sys, json
J = json.load(open(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
f = lambda x, n=3: 'n/a' if x is None else f'{x:.{n}f}'
ci = lambda r: f"{f(r['auc'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]"
print(f"inputs: real {J['real']} {J['real_md5']} (n {J['n_real']}, {J['n_real_groups']} windows); fake {J['fake']} {J['fake_md5']} (n {J['n_fake']}, {J['n_fake_groups']} hosts); shared groups {J['shared_groups']}; "
      f"frame {J.get('frame')}; padded crops dropped (real, fake) {J.get('padded_dropped')}; diff.py {J['code_md5']}; planted +{J['plant_grey']} grey\n")
print('| rank | feature | real mean (sd) | fake mean | d = (fake − real) / sd_real | AUC (fake = 1) [95 % window-bootstrap] |'); print('|---|---|---|---|---|---|')
for i, r in enumerate(J['ranked'][:N]):
    c = f" [{f(r['ci'][0])}, {f(r['ci'][1])}]" if 'ci' in r else ''
    print(f"| {i + 1} | {r['feat']} | {r['real_mean']:.4g} ({r['real_sd']:.3g}) | {r['fake_mean']:.4g} | {r['d']:+.2f} | {f(r['auc'])}{c} |")
print('\n| classifier (out-of-fold, GroupKFold 5 by window / host) | AUC [95 %] |'); print('|---|---|')
for k, lab in (('feat_logit', 'handcrafted, logistic'), ('feat_gbm', 'handcrafted, gradient boosting'), ('cnn', 'small CNN, surface-aligned stack o −3..+6'),
               ('ctrl_real_vs_real_gbm', 'CONTROL real vs real (window halves), GBM; want ~.5'), ('ctrl_planted_gbm', 'CONTROL planted (+grey at s+1, s+2 in K, half the windows), GBM; want high'),
               ('cnn_ctrl_real_vs_real', 'CONTROL real vs real, CNN; want ~.5'), ('cnn_ctrl_planted', 'CONTROL planted, CNN; want high')):
    if k in J: print(f'| {lab} | {ci(J[k])} |')
print('\n| feature group (GBM on that group only) | AUC [95 %] |'); print('|---|---|')
for k, v in J['group_auc'].items(): print(f'| {k} | {ci(v)} |')
print('\nGBM permutation importance (AUC drop, mean over test folds), top 25: ' + ', '.join(f'{n} {v:+.3f}' for n, v in J['feat_gbm'].get('perm_top', [])))
if 'cnn_attrib' in J:
    A = J['cnn_attrib']; print('\n| CNN occlusion (test-fold AUC after the change; base ' + f"{A['base']:.3f}" + ') | AUC | drop |'); print('|---|---|---|')
    for k, v in A.items():
        if k != 'base': print(f'| {k} | {v:.3f} | {A["base"] - v:+.3f} |')
