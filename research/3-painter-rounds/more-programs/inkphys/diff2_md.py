""""""
import sys, json
J = json.load(open(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
ci = lambda r: f"{r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]"
print(f"frame {J['frame']}; real {J['real']} {J['real_md5']} (n {J['n_real']}, {J['n_real_groups']} windows); painted {J['fake']} {J['fake_md5']} (n {J['n_fake']}, {J['n_fake_groups']} host windows, {J['shared_groups']} shared); "
      f"strong {J['strong_md5']} (n {J['n_strong']}); diff2.py {J['code_md5']}; {J['n_tests']} features, Bonferroni |z| > {J['z_bonferroni']}\n")
print('| rank by \\|z\\| | feature | real mean (sd) | painted mean | strong-real mean | Δ (painted − real) ± cluster-bootstrap se | z | Bonferroni | d | AUC (painted = 1) | positive control (strong > faint) |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for i, r in enumerate(J['ranked'][:N]):
    a = f"{r['auc']:.3f}" + (f" [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}]" if 'auc_ci' in r else '')
    pc = {None: '', True: 'pass', False: '**FAIL**'}[r['posctrl_pass']]
    print(f"| {i + 1} | {r['feat']} | {r['real_mean']:.4g} ({r['real_sd']:.3g}) | {r['fake_mean']:.4g} | {r['strong_mean']:.4g} | {r['diff']:+.4g} ± {r['se']:.3g} | {r['z']:+.1f} | {'yes' if r['bonferroni'] else ''} | {r['d']:+.2f} | {a} | {pc} |")
print('\n| classifier / control (out-of-fold, GroupKFold 5 by window) | AUC [95 %] |'); print('|---|---|')
rows = [('feat_logit', 'handcrafted, logistic'), ('feat_gbm', 'handcrafted, gradient boosting'), ('ctrl_real_vs_real_gbm', 'CONTROL real vs real, random half of letters in every window (matched design), GBM'),
        ('ctrl_real_vs_real_windowhalves_gbm', 'CONTROL real vs real, window halves (secondary), GBM'), ('cnn', 'small CNN'), ('cnn_ctrl_real_vs_real', 'CONTROL real vs real (letter split), CNN'), ('cnn_ctrl_planted8', 'CONTROL planted +8 grey (letter split), CNN')]
for k, lab in rows:
    if k in J: print(f'| {lab} | {ci(J[k])} |')
for P, v in J['ctrl_planted'].items(): print(f'| CONTROL planted +{float(P):.0f} grey on layers r+1, r+2 inside K, random half of letters, GBM | {ci(v)} |')
print('\n| feature group (GBM on that group only) | AUC [95 %] |'); print('|---|---|')
for k, v in J['group_auc'].items(): print(f'| {k} | {ci(v)} |')
print('\nGBM permutation importance (test-fold AUC drop), top 15: ' + ', '.join(f'{n} {v:+.3f}' for n, v in J['feat_gbm'].get('perm_top', [])[:15]))
if 'cnn_attrib' in J:
    A = J['cnn_attrib']; print(f"\n| CNN occlusion (test-fold AUC after the change; base {A['base']:.3f}) | AUC | drop |"); print('|---|---|---|')
    for k, v in A.items():
        if k != 'base': print(f"| {k} | {v:.3f} | {A['base'] - v:+.3f} |")
