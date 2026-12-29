"""Builds obs_v5f.py / obs_twin_v5f.py from obs_v5e.py / obs_twin_v5e.py by exact replacements (the judge the test rules sec 2.2 - 2.4; the checker 10:56 label range .10).
With --folds-json, extra cross-fit passes of every fitted judge (argus3 probe pc + rs, CHO pc + rs, the five cues; in the twin run the twin's probe) on the SAME crops and features in the same process:
  aligned    fitted on fold 1 - k (as v5e). Decides faint and mid.
  loo_group  the judge for a crop of cgen fold k, overlap group g is fitted on fold k without g, never on fold 1 - k (asserted). Report-only for realism; the twin gate must pass on it too (twin_eval_v2).
  loo_purged (--purge-source) the same, and no training crop shares a group with the scored crop by background or by source letter: training avoids {g} + H in both, H = source groups of a scored synthetic, one fit
             per (g, H). DECIDES STRONG (the judge the test rulese1a67). Sources = every planted letter whose ink mask touches the 64 x 64 crop or the accepted unit (the parent's src field names the FIRST planted unit).
A non-dry judging run with --folds-json but without --purge-source is refused. 'observers' / 'cues_real_vs_synth' = the deciding read; 'passes' holds all three. Strong = 'UNEVALUABLE = NOT PASSED' when, under the
purge, the probe's real-vs-blank AUC is below .85 or the purge takes CHO's below .85, a side has no scored crop, or > 10 % of its synthetic crops have no score; nothing stands in. CNN in strong: veto only.
Without --folds-json nothing changes against v5e (= v5d)."""
import hashlib
S = 'LABS/first_painters/code/'; m5 = lambda s: hashlib.md5(s.encode()).hexdigest()
def rep(t, a, b): assert t.count(a) == 1, (t.count(a), a[:90]); return t.replace(a, b)
FA = "ap.add_argument('--folds-json', help=\"JSON with fold_of_segment {segment: 0 | 1}: replaces the shuffled fold assignment (nothing else)\")\n"
PA = "ap.add_argument('--purge-source', action='store_true', help='LOO-group pass: no training crop may share an overlap group with the scored crop, by background or by source letter')\n"
GU = "assert not A.purge_source or A.folds_json, '--purge-source needs --folds-json'\nassert A.dry or not A.folds_json or A.purge_source or getattr(A, 'record_placements', False), 'REFUSED: a judging run with --folds-json needs --purge-source (the judge the test rulese1a67)'\n"
SR = '''def srcs_of(pu_, masks, cy, cx, v):
    """segments of every planted letter whose ink mask touches the crop or the accepted unit's ridge (a ring's centre crop can be empty); none found: all letters of the try"""
    assert len(pu_) == len(masks); s = sl(cy, cx); r = {q['seg'] for q, m in zip(pu_, masks) if m[s].any() or m[v['ry'], v['rx']].any()}; return sorted(r or {q['seg'] for q in pu_})
'''
def build(t):
    a = "def planted_crops(n, outv,"; t = rep(t, a, SR + a)
    a = "real_uid=f'{n}|real|{u[\"k\"]}', **info)\n                data.append(d); a3_add(d, outv)\n"; t = rep(t, a, a.replace("                data.append", "                if MODE == 'synth': d['_srcs'] = srcs_of(pu_, masks, cy, cx, v)\n                data.append"))
    a = "try_=tr, k_place=kk)\n                            data.append(d); a3_add(d, outv)\n"
    if a in t: t = rep(t, a, a.replace("                            data.append", "                            d['_srcs'] = srcs_of(pu_, masks, cy, cx, v); data.append"))
    t = rep(t, "FOLD = {s: i % 2 for i, s in enumerate(_s)}; FJ_MD5 = None\n", "FOLD = {s: i % 2 for i, s in enumerate(_s)}; FJ_MD5 = None; GROUP = None; FJ_FOLD = None\n")
    t = rep(t, FA, FA + PA)
    a = "TPG = A.tp_gen is not None\n"; t = rep(t, a, GU + a)
    t = rep(t, "_fj = json.loads(_fj)['fold_of_segment']\n", "_fg = json.loads(_fj)['groups']; _fj = json.loads(_fj)['fold_of_segment']; FJ_FOLD = dict(_fj); GROUP = {s: g for g, ss in _fg.items() for s in ss}\n"
            "    assert sum(map(len, _fg.values())) == len(GROUP) and all(s in GROUP for s in SEGS) and all(len({_fj[s] for s in ss}) == 1 for ss in _fg.values()), 'groups: every segment in one group, every group in one fold'\n")
    a = "def auc(pos, neg):\n    if not len(pos) or not len(neg): return None\n"
    t = rep(t, a, '''GRPA = np.array([GROUP[d['seg']] for d in data], object) if GROUP is not None else None; LOO_MISS = {}; LOO_LEFT = {}; SCORED = {}; SC_KEEP = {}
SRCG = [frozenset(GROUP[s] for s in (d.get('_srcs') or [d['src_seg']])) if d['kind'] == 'synth' else frozenset() for d in data] if GROUP is not None else None
def loo_train(g, H, use, purge):
    """training rows of the judge for overlap group g (H = groups of the scored synthetic's source letters; used only with purge)"""
    k = FJ_FOLD[next(s for s in SEGS if GROUP[s] == g)]; ok = (FOLDA == k) & (GRPA != g) & use
    if purge: bad = {g} | set(H); ok &= np.array([GRPA[i] not in bad and not (SRCG[i] & bad) for i in range(len(data))], bool)
    tri = np.nonzero(ok)[0]
    assert {FJ_FOLD[s] for s in SEGA[tri].tolist()} <= {k}, 'LOO-group judge fitted on the other cgen fold'; assert g not in {GROUP[s] for s in SEGA[tri].tolist()}, 'LOO-group judge fitted on its own overlap group'
    if purge: assert not any((SRCG[i] | {GRPA[i]}) & ({g} | set(H)) for i in tri), 'purge: shared letter left in training'
    return tri
def loo_jobs(task, purge):
    """-> [(training rows, scored rows)]: one fit per group g, with purge one per (g, source groups of the scored synthetic)"""
    neg = 'blank' if task == 'pc' else 'synth'; use = np.isin(KIND, ['real', neg]); out = []
    for g in sorted(set(GRPA.tolist())):
        te = np.nonzero((GRPA == g) & (use | (task == 'pc')))[0]; by = {}
        for i in te: by.setdefault(tuple(sorted(SRCG[i] - {g})) if purge else (), []).append(i)
        for H in sorted(by):
            tei = np.array(by[H], int); tri = loo_train(g, H, use, purge); assert {FJ_FOLD[s] for s in SEGA[tei].tolist()} == {FJ_FOLD[s] for s in SEGS if GROUP[s] == g}; out.append((tri, tei))
    return out
def loo_left(task, jobs):
    """training crops left for the crops of each bin (all bins are trained together; same_bin_* = those of the scored crop's own bin), and crops without a usable fit"""
    R_ = {k: {} for k in ('real', 'synth', 'blank')}; rows = {}
    for tri, tei in jobs:
        kt, st_ = KIND[tri], ST[tri]; c = {b: (int((st_ == b).sum()), int(((st_ == b) & (kt == 'real')).sum())) for b in BINS}; ok = len(tri) > 0 and len(set(kt)) == 2
        for i in tei:
            for w_ in ('both_folds', f'fold_{FOLDA[i]}'): rows.setdefault((KIND[i], ST[i], w_), []).append((len(tri), c[ST[i]][0], c[ST[i]][1], c[ST[i]][0] - c[ST[i]][1], ok))
    for (k, st, w_), v in sorted(rows.items()):
        v = np.array(v); R_[k].setdefault(st, {})[w_] = dict(n=len(v), unscored=int((v[:, 4] == 0).sum()), **{f'{nm}_{w}': float(fn(v[:, j])) for j, nm in enumerate(('train', 'same_bin', 'same_bin_real', 'same_bin_' + ('blank' if task == 'pc' else 'synth'))) for w, fn in (('min', np.min), ('median', np.median))})
    return R_
def run_loo(F, fit, task, purge=False):
    """run_obs with the training set inside the crop's own cgen fold, its overlap group left out. Same rows, weights, fit and scoring."""
    sc = np.full(len(data), np.nan); pn_ = 'loo_purged' if purge else 'loo_group'; jobs = loo_jobs(task, purge); LOO_LEFT.setdefault(pn_, {})[task] = loo_left(task, jobs)
    for tri, tei in jobs:
        if not len(tri) or len(set(KIND[tri])) < 2: continue
        sc[tei] = fit(F[tri].astype(np.float64), weights([data[i] for i in tri]), (KIND[tri] == 'real').astype(float), F[tei].astype(np.float64))
    LOO_MISS.setdefault(pn_, {})[task] = {k: {st: int((np.isnan(sc) & (ST == st) & (KIND == k)).sum()) for st in ('faint', 'mid', 'strong')} for k in (('real', 'blank', 'synth') if task == 'pc' else ('real', 'synth'))}   # crops no judge of this pass could score
    return sc
def run_purged(F, fit, task): return run_loo(F, fit, task, True)
''' + a)
    a = '''OBS = dict(argus3_probe=obs_report(run_obs(F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2]))), 'pc'), run_obs(F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2]))), 'rs') if HAS_SYN else None),
           cho=obs_report(run_obs(F_CHO, fit_cho, 'pc'), run_obs(F_CHO, fit_cho, 'rs') if HAS_SYN else None))
'''
    b = '''def obs_pass(run, name):
    r_ = {}; SCORED[name] = {}; SC_KEEP[name] = {}
    for o, F_, fit_ in (('argus3_probe', F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2])))), ('cho', F_CHO, fit_cho)):
        pc_ = run(F_, fit_, 'pc'); rs_ = run(F_, fit_, 'rs') if HAS_SYN else None; r_[o] = obs_report(pc_, rs_); SC_KEEP[name][o, 'pc'] = pc_; SC_KEEP[name][o, 'rs'] = rs_
        SCORED[name][o] = {t_: {k: {st: int((~np.isnan(s_) & (KIND == k) & (ST == st)).sum()) for st in BINS} for k in (('real', 'blank', 'synth') if t_ == 'pc' else ('real', 'synth'))} for t_, s_ in (('pc', pc_), ('rs', rs_)) if s_ is not None}
    return r_
'''
    t = rep(t, a, b + '''OBS = obs_pass(run_obs, 'aligned'); PASSES = None
def merged(al, lo): return {o: {st: (lo if st == 'strong' else al)[o][st] for st in BINS} for o in al}   # strong = LOO-group, faint / mid = aligned (the judge 8492979d)
STRONG = 'loo_purged' if A.purge_source else 'loo_group'
if GROUP is not None:
    PASSES = dict(aligned=dict(observers=OBS), loo_group=dict(observers=obs_pass(run_loo, 'loo_group')))
    if A.purge_source: PASSES['loo_purged'] = dict(observers=obs_pass(run_purged, 'loo_purged'))
    OBS = merged(OBS, PASSES[STRONG]['observers'])
''')
    a = '''d['_mask']) for d in data], np.float64); CUE_OUT = {}
    for name, cols in CUES.items():
        sc = run_obs(F_CUE[:, cols], fit_lr, 'rs'); CUE_OUT[name] = {}
        CF_UNSC[name] = {'''
    i = t.index(a); assert t.count(a) == 1; e = "    tick('cues', t0)\n"; assert t.count(e) == 1; j = t.index(e); body = t[i + len("d['_mask']) for d in data], np.float64); CUE_OUT = {}\n"):j]
    fn = '    def cue_pass(run, name_):\n        out_, uns_ = {}, {}\n' + ''.join('    ' + l + '\n' for l in body.splitlines()).replace('run_obs(', 'run(').replace('CUE_OUT[', 'out_[').replace('CF_UNSC[', 'uns_[') + '        return out_, uns_\n'
    a_ = "fit_lr, 'rs'); out_[name] = {}\n"; assert fn.count(a_) == 1; fn = fn.replace(a_, "fit_lr, 'rs'); out_[name] = {}; SC_KEEP.setdefault(name_, {})['cue_' + name, 'rs'] = sc\n")
    t = t[:i] + "d['_mask']) for d in data], np.float64)\n" + fn + '''    CUE_OUT, CF_UNSC = cue_pass(run_obs, 'aligned')
    if GROUP is not None:
        PASSES['aligned'].update(cues_real_vs_synth=CUE_OUT, cues_unscored=CF_UNSC)
        for _n, _r in (('loo_group', run_loo), ('loo_purged', run_purged)):
            if _n in PASSES: _cl, _ul = cue_pass(_r, _n); PASSES[_n].update(cues_real_vs_synth=_cl, cues_unscored=_ul)
        CUE_OUT, CF_UNSC = merged(CUE_OUT, PASSES[STRONG]['cues_real_vs_synth']), merged(CF_UNSC, PASSES[STRONG]['cues_unscored'])
''' + t[j:]
    a = "    cand = [o for o in order if pcs[o] is not None]\n"
    t = rep(t, a, "    cand = [o for o in order if pcs[o] is not None and not (GROUP is not None and st == 'strong' and o == 'cnn_frozen')]   # strong: the aligned CNN is a veto only\n")
    a = "def side(ds):\n"
    t = rep(t, a, '''FLAGS = None
if GROUP is not None:
    def _rs(p, o, st): return PASSES[p]['observers'][o][st]['real_vs_syn_auc']
    PN = [p for p in ('aligned', 'loo_group', 'loo_purged') if p in PASSES]; FLAGS = {st: [] for st in BINS}
    _d = {st: None if not HAS_SYN or _rs(STRONG, 'argus3_probe', st) is None or _rs('aligned', 'argus3_probe', st) is None else _rs(STRONG, 'argus3_probe', st) - _rs('aligned', 'argus3_probe', st) for st in BINS}
    if _d['strong'] is not None and _d['strong'] > .10: FLAGS['strong'].append('fold coupling')
    for st in ('faint', 'mid'):
        _v = VERDICT[st]; _o = 'argus3_probe' if _v['rule'] == 'original R1' else SUBST[st].get('best'); _t = PASS_MAX if _v['rule'] == 'original R1' else RS_MAX
        if HAS_SYN and str(_v['verdict']).replace('DRY (not a result): ', '') == 'PASS' and OBS[_o][st]['real_vs_syn_auc'] >= _t - .10 - 1e-12: FLAGS[st].append('near the threshold; the fold read may flatter')
    def strong_fail_safe():
        """the judge (11) 2.3 on the purged pass -> reasons why strong is UNEVALUABLE (empty = evaluable)"""
        why = []; P_, U_ = (PASSES[p]['observers'] for p in ('loo_purged', 'loo_group')); n_ = SCORED['loo_purged']['argus3_probe']; pc = P_['argus3_probe']['strong']['pc_auc']
        if pc is None or pc < PC_MIN: why.append(f'positive control: argus3 probe real-vs-blank {pc} < {PC_MIN}')
        a_, b_ = U_['cho']['strong']['pc_auc'], P_['cho']['strong']['pc_auc']
        if a_ is not None and a_ >= SEC_PC_MIN and (b_ is None or b_ < SEC_PC_MIN): why.append(f'positive control: the purge takes CHO real-vs-blank from {a_} to {b_} (< {SEC_PC_MIN})')
        if HAS_SYN:
            for t_ in ('rs', 'pc'):
                for k in ('real', 'synth'):
                    if not n_[t_][k]['strong']: why.append(f'no scored {k} crop ({t_})')
                nt = COUNTS['synth']['strong']; un = nt - n_[t_]['synth']['strong']
                if nt and un > .10 * nt: why.append(f'{un} of {nt} synthetic crops unscored ({t_}) > 10 %')
        return why
    FAILSAFE = None
    if A.purge_source and MODE == 'synth':
        FAILSAFE = strong_fail_safe(); UNEV = 'UNEVALUABLE = NOT PASSED'
        if FAILSAFE:
            VERDICT['strong'] = dict(VERDICT['strong'], verdict=UNEV, verdict_before_fail_safe=VERDICT['strong']['verdict'], unevaluable_why=FAILSAFE)
            PRIMARY['strong'] = dict(PRIMARY['strong'], verdict=UNEV, verdict_before_fail_safe=PRIMARY['strong']['verdict']); SUBST['strong'] = dict(SUBST['strong'], decision=UNEV, decision_before_fail_safe=SUBST['strong'].get('decision'))
    def common_reads():
        """every read on the crops that ALL passes scored (like for like)"""
        out = {}
        for o, t_ in SC_KEEP['aligned']:
            S_ = [SC_KEEP[p][o, t_] for p in PN]
            if any(s is None for s in S_): continue
            ok = np.all([~np.isnan(s) for s in S_], 0); pairs = dict(real_vs_blank=('real', 'blank'), syn_vs_blank=('synth', 'blank')) if t_ == 'pc' else dict(real_vs_syn=('real', 'synth'))
            out[f'{o}|{t_}'] = {st: dict(n={k: int((ok & (ST == st) & (KIND == k)).sum()) for k in (('real', 'blank', 'synth') if t_ == 'pc' else ('real', 'synth'))}, **{nm: {p: pair_auc(s, st, *pr, ok) for p, s in zip(PN, S_)} for nm, pr in pairs.items()}) for st in BINS}
        return out
    PASSES.update(decides=dict(faint='aligned', mid='aligned', strong=STRONG, cnn_frozen='aligned folds; veto only in strong'), real_vs_syn_strong_pass_minus_aligned=_d, unscored_crops=LOO_MISS, test rules='the judge (7) 8492979d, (11) d17e1a67; the checker 10:56',
                  n_groups_per_fold={k: len({GROUP[s] for s in SEGS if FOLD[s] == k}) for k in (0, 1)}, purge_source=bool(A.purge_source), training_left=LOO_LEFT, common_scored_subset=common_reads(), strong_fail_safe=FAILSAFE,
                  cnn_aligned_strong=None if 'cnn_frozen' not in OBS else OBS['cnn_frozen']['strong'],
                  synth_with_source_letter_in_another_group_REPORT_ONLY={st: dict(n_synth=int(((KIND == 'synth') & (ST == st)).sum()), n=int(sum(bool(SRCG[i] - {GRPA[i]}) and ST[i] == st for i in range(len(data))))) for st in BINS})
    for p in PN: PASSES[p]['n_scored'] = SCORED[p]
    def show():
        _f = lambda v: 'n/a' if v is None else f'{v:.3f}'
        for st in BINS:
            for p in PN:
                for o in ('argus3_probe', 'cho'):
                    q = PASSES[p]['observers'][o][st]; w = q['real_vs_syn_auc_per_fold'] or {0: None, 1: None}; cm = PASSES['common_scored_subset'].get(f'{o}|rs', {}).get(st, {}).get('real_vs_syn', {}).get(p)
                    print(f"{st:6s} {p:10s} {o:12s} real-vs-blank {_f(q['pc_auc'])} (fold 0 {_f(q['pc_auc_per_fold'][0])}, fold 1 {_f(q['pc_auc_per_fold'][1])}) real-vs-synth {_f(q['real_vs_syn_auc'])} (fold 0 {_f(w[0])}, fold 1 {_f(w[1])}) on the common subset {_f(cm)}", '<- decides' if p == PASSES['decides'][st] else '')
                if HAS_SYN: print(f"{st:6s} {p:10s} cues (folded)", {c: _f(v[st]['auc_sym']) for c, v in PASSES[p]['cues_real_vs_synth'].items()})
            if 'cnn_frozen' in OBS: print(f"{st:6s} CNN aligned: real-vs-blank {_f(OBS['cnn_frozen'][st]['pc_auc'])} real-vs-synth {_f(OBS['cnn_frozen'][st]['real_vs_syn_auc'])}", '(veto only)' if st == 'strong' else '')
        print('STRONG', VERDICT['strong']['verdict'], '| fail-safe', FAILSAFE)
    def show_counts():
        for p in PN[1:]:
            for t_ in LOO_LEFT.get(p, {}):
                print(f'{p} {t_} unscored', json.dumps(LOO_MISS[p][t_]))
                for k in ('real', 'synth'):
                    for st in BINS:
                        for w_, v in LOO_LEFT[p][t_][k].get(st, {}).items(): print(f"{p} {t_} {st} {k} {w_}: training crops min {v['train_min']:.0f} median {v['train_median']:.0f}, same bin min {v['same_bin_min']:.0f} median {v['same_bin_median']:.0f}, n {v['n']} unscored {v['unscored']}")
    show_counts()
    if not A.dry: show(); print('FLAGS', json.dumps(FLAGS), flush=True)
''' + a)
    return rep(t, "    cues_raw_real_vs_synth=RAW_OUT, percrop_cues=PERCROP,", "    **(dict(passes=PASSES, flags=FLAGS) if GROUP is not None else {}),\n    cues_raw_real_vs_synth=RAW_OUT, percrop_cues=PERCROP,")
for p, md5, o in (('obs_v5e.py', '67ccd31df9798a7c171c5972d10ad7c4', 'obs_v5f.py'), ('obs_twin_v5e.py', '377769cd48a46869c71fe82091edf0cf', 'obs_twin_v5f.py')):
    t = open(S + p).read(); assert m5(t) == md5, p; t = build(t); compile(t, o, 'exec'); open(S + o, 'w').write(t); print(o, m5(t))
