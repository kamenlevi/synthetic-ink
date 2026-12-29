"""lab sim2: assemble SIM2_RESULT.txt / .json and FEATURES.tsv (for lab sim's C4) from the observer outputs and judge2's judgement. Report-only.
"""
import os, json, hashlib, glob, time
import numpy as np
L2 = 'LABS/LAB_SIM2_0211'; OB = f'{L2}/out/obs'; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
def J(p): return json.load(open(p)) if os.path.exists(p) else None
def calib():
    T = {}
    for l in open('LABS/LAB_SIM_0211/CALIB.tsv'):
        if l.startswith('#') or l.startswith('cal_id'): continue
        f = l.rstrip('\n').split('\t'); T[f[0]] = dict(gain=float(f[9]), lo=float(f[10]), hi=float(f[11]), word=f[12])
    return T
def main():
    O = {c: J(f'{OB}/obs_{c}.json') for c in ('0B', '1B')}; OBv = {c: J(f'{OB}/obs_{c}_B.json') for c in ('0B', '1B')}; JD = J(f'{L2}/out/judge/J2_F1.json'); T = calib()
    PV = {c: J(f'{OB}/obs_{c}_pv.json') for c in ('0B', '1B')}; PR = {c: J(f'{L2}/out/probe/probe_{c}.json') for c in ('0B', '1B')}
    import sys; sys.path.insert(0, f'{L2}/code'); import observer as OBS
    for c in ('0B', '1B'):
        f = f'{OB}/obs_{c}_pv_percrop.npz'
        if PV[c] and os.path.exists(f):
            Z = np.load(f); ref = 'H' if c == '0B' else 'L'; PV[c]['paired_diff'] = {}
            for v in ('P3', 'P4', 'P34'):
                if f'held {v} usual' in Z: PV[c]['paired_diff'][f'{v} minus today\'s paint ({ref}), same crops'] = OBS.boot(Z[f'held {v} usual'] - Z[f'held {ref} usual'], Z['place'])
    out = []; P = out.append; now = time.strftime('%Y-%m-%d %H:%M:%S')
    P(f'SIM2_RESULT, lab sim2, {now}. REPORT-ONLY, UNPROVEN until the checker replays. A fast predictor of the 2D gate reader (net S, 19,200 steps) from the paint alone: no reader trained.')
    P('Routes: (3) LINEAR IDEAL OBSERVER on the painter lab\'s own training crops (F1) + LETTER MATCHED FILTER (F2); (2) FROZEN-ENCODER PROBE (report-only, below if run).')
    P('Judged by lab sim\'s PASS_RULE.md cb827127 (+ amendment 1, the test rules with lab sim\'s own analyze.py functions; only load() replaced. the test rules: drop-only at most; (83) 2(iii): report-only for 3D and texture versions.')
    P('')
    if JD:
        P('== 1. JUDGEMENT OF F1 (verbatim lines of analyze.py\'s rule) ==')
        P(open(f'{L2}/out/judge/J2_F1.txt').read().rstrip())
        P('')
        if os.path.exists(f'{L2}/CAVEATS_F1.txt'): P('== 1b. CAVEATS (skeptic review, CAVEATS_F1.txt) =='); P(open(f'{L2}/CAVEATS_F1.txt').read().rstrip()); P('')
        bf = f'{L2}/out/judge/BASELINE_strength_only.txt'
        if os.path.exists(bf): P('== 1c. POST-HOC BASELINE, realised paint strength only, the same judge (code/baseline_strength.py; NOT a candidate, named after the judgement) =='); [P('  ' + l) for l in open(bf).read().splitlines() if l.startswith(('R1 PASS', 'R1 FAIL', 'OUTCOME', 'R4,', '  R3:', '  R1:', '  R5:', '  R2:'))]; P('')
    P('== 2. PER CELL (crops: training half of the cell, 480 a variant, 2-fold by place inside the half; ranges = places resampled) ==')
    P('cell / scroll | variant | F1 observer held-out gain [95 %] (own) | paired-blank recipe | letter: realised strength, d\'(q) [95 %], d\'(optimal depth, cv) | moved-label gain')
    for c in ('0B', '1B'):
        if not O[c]: P(f'  {c}: missing'); continue
        for v, r in list(O[c]['variants'].items()) + ([('B', OBv[c]['variants']['B'])] if OBv[c] and 'B' in OBv[c]['variants'] else []):
            u, pa, le = r['usual'], r['paired'], r['letter']
            P(f"  {c} {'0139' if c == '0B' else '0814'} | {v:4s} | {u['heldout'][0]:+.4f} [{u['heldout'][1]:+.4f}, {u['heldout'][2]:+.4f}] (own {u['own'][0]:+.4f}) | {pa['heldout'][0]:+.4f} | {le['strength_realised'][0]:.4f}, {le['dprime_q'][0]:.2f} [{le['dprime_q'][1]:.2f}, {le['dprime_q'][2]:.2f}], {le['dprime_opt_cv']:.2f} | {u['moved_label'][0]:+.4f}")
        for k, x in O[c]['cross'].items(): P(f'    cross {c}: {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]')
        if 'real' in O[c]:
            r = O[c]['real']; P(f"    REAL ink {c} (arm R crops, {r['places']} places): moved-label gain {r['moved_label'][0]:+.4f} [{r['moved_label'][1]:+.4f}, {r['moved_label'][2]:+.4f}]")
            for k, x in r.items():
                if k not in ('moved_label', 'places'): P(f'      {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]')
    P('')
    F = {}
    def f1(cid): return JD['cells'][cid]['sim'] if JD and cid in JD['cells'] else None
    def lv(c, v, key='dprime_q'):
        src = OBv[c] if v == 'B' else O[c]
        return src['variants'][v]['letter'][key][0] if src and v in src['variants'] else np.nan
    def lse(c, v, key='dprime_q'):
        src = OBv[c] if v == 'B' else O[c]
        if not (src and v in src['variants']): return np.nan
        x = src['variants'][v]['letter'][key]; return (x[2] - x[1]) / 3.92
    MAPF2 = {'L-0B': [('0B', 'L')], 'H-0B': [('0B', 'H')], 'L-1B': [('1B', 'L')], 'H-1B': [('1B', 'H')], 'PL-0B': [('0B', 'L')], 'PL-1B': [('1B', 'L')], 'PH-1B': [('1B', 'H')],
             'M-0B': [('0B', 'L')], 'M-1B': [('1B', 'L')], 'G4-W': [('0B', 'W'), ('1B', 'W')], 'G4-S': [('0B', 'H'), ('1B', 'L')], 'G4-B': [('0B', 'B'), ('1B', 'B')]}
    rows = ['cal_id\tF1\tF1_se\tF2\tF2_se']
    for cid, src in MAPF2.items():
        s = f1(cid); d = float(np.mean([lv(c, v) for c, v in src])); dse = float(np.sqrt(np.sum([lse(c, v) ** 2 for c, v in src])) / len(src)); F[cid] = dict(F1=s[0] if s else None, F1_se=s[1] if s else None, F2=d, F2_se=dse)
        rows.append(f"{cid}\t{s[0] if s else 'NA'}\t{s[1] if s else 'NA'}\t{d}\t{dse}")
    open(f'{L2}/FEATURES.tsv', 'w').write('# lab sim2 FEATURES.tsv for lab sim C4 (FEATURES_NAMED.md db46636a). F1 = judged s of judge2 (analyze.stat, place bootstrap se); F2 = letter d\'(q) of the paint each cell is READ on, se = 95 % place range / 3.92.\n# G4 cells = mean of the two one-scroll cells (0B = PHerc0139, 1B = PHerc0814); gate4\'s own cells held both scrolls. Report-only.\n' + '\n'.join(rows) + '\n')
    P('== 3. FEATURES (FEATURES.tsv, for lab sim\'s C4) beside the published full runs ==')
    P('cal_id | published held-out gain [95 %] word | F1 | F2')
    for cid in MAPF2:
        t = T[cid]; x = F[cid]; P(f"  {cid:6s} | {t['gain']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] {t['word']:26s} | {x['F1']:+.4f} | {x['F2']:.2f}" if x['F1'] is not None else f'  {cid}: F1 missing')
    ok = [c for c in MAPF2 if F[c]['F1'] is not None]
    if len(ok) >= 4:
        from scipy import stats
        y = [T[c]['gain'] for c in ok]; P(f"  Spearman F1 vs published {stats.spearmanr([F[c]['F1'] for c in ok], y).correlation:+.3f}; F2 vs published {stats.spearmanr([F[c]['F2'] for c in ok], y).correlation:+.3f} ({len(ok)} cells; F2 is printed, not judged)")
    P('')
    P('== 4. STRENGTH CURVES, report-only (F1 and F2 at .068 / .10 / .13 / .17 per scroll, the same crops) ==')
    for c in ('0B', '1B'):
        if O[c]: P(f"  {c} {'0139' if c == '0B' else '0814'}: " + ' | '.join(f"{v} F1 {O[c]['variants'][v]['usual']['heldout'][0]:+.4f}, d' {O[c]['variants'][v]['letter']['dprime_q'][0]:.2f}" for v in ('L', 'V10', 'V13', 'H') if v in O[c]['variants']))
    if any(PV.values()):
        P(''); P('== 5. PAINTER VERSIONS P3 / P4 / P34 and CUE-ONLY lines (the test rulesb), report-only, NEVER a drop or a "better" ((83) 2(iii)) ==')
        for c in ('0B', '1B'):
            if not PV[c]: continue
            for v, r in PV[c]['variants'].items(): P(f"  {c} {v:4s}: F1 held-out {r['usual']['heldout'][0]:+.4f} [{r['usual']['heldout'][1]:+.4f}, {r['usual']['heldout'][2]:+.4f}] | d'(q) {r['letter']['dprime_q'][0]:.2f} | strength {r['letter']['strength_realised'][0]:.4f}")
            for k, x in PV[c].get('paired_diff', {}).items(): P(f'    {c} {k}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]')
    if any(PR.values()):
        P(''); P('== 6. FROZEN-ENCODER PROBE (route 2), report-only ==')
        for c in ('0B', '1B'):
            if not PR[c]: continue
            for e, d in PR[c]['enc'].items(): P(f'  {c} encoder {e}: ' + ' | '.join(f"{v} {x['heldout'][0]:+.4f} [{x['heldout'][1]:+.4f}, {x['heldout'][2]:+.4f}]" for v, x in d.items()))
        P('  (M above = the mixed-fitted probe on its own mixed crops; read on .068 crops it is in the post-hoc table below. RAND = random net S, BN set on 64 bare crops of the cell; R71 / R81 = gate4 real-ink reader of the same cell, own training half.)')
        for f, title in ((f'{L2}/out/probe/PROBE_TABLE_posthoc.txt', 'POST-HOC table (the probe was never pre-registered as a feature; prints only)'), (f'{L2}/logs/probe_audit.log', 'AUDIT of the real-ink-reader lines (code/probe_audit.py): AUC on the other part, painted / bare / bare with labels turned 180 deg')):
            if os.path.exists(f): P('  ' + title + ':'); [P('    ' + l) for l in open(f).read().splitlines() if l.strip() and not l.startswith(('Warning', '/'))]
    if not any(PV.values()): P(''); P('== 5. PAINTER VERSIONS: NOT READ. P3 / P34 out by the test rules and P4 held back by the painter lab (12:31, fit_paintv mask fault); 1B crops were built (gen2 pv), the 0B build and both readings were stopped at 12:33. ==')
    if os.path.exists(f'{L2}/PREDICT_3D.txt'): P(''); P('== 7. BLIND 3D PREDICTION, filed before the 3D test\'s reading (PREDICT_3D.txt ' + md5(f'{L2}/PREDICT_3D.txt') + ') =='); P(open(f'{L2}/PREDICT_3D.txt').read().rstrip())
    files = sorted(glob.glob(f'{OB}/*.json') + glob.glob(f'{OB}/*.npz') + glob.glob(f'{L2}/out/judge/*') + glob.glob(f'{L2}/out/probe/*.json') + [f'{L2}/FEATURES.tsv'])
    code = sorted(glob.glob(f'{L2}/code/*.py'))
    P(''); P('== FILES (md5) =='); [P(f'  {md5(f)}  {f}') for f in files + code]
    open(f'{L2}/SIM2_RESULT.txt', 'w').write('\n'.join(out) + '\n')
    json.dump(dict(time=now, features=F, judge=JD, obs={c: O[c] for c in O}, obs_B=OBv, pv=PV, probe=PR, files={f: md5(f) for f in files}, code={f: md5(f) for f in code}), open(f'{L2}/SIM2_RESULT.json', 'w'), indent=1, default=float)
    print('\n'.join(out))
if __name__ == '__main__': main()
