"""Builds obs_v5e.py, obs_twin_v5e.py and r1_v4.py from their frozen parents by exact replacements (each pattern must occur once; parent md5s asserted).
1. --folds-json FILE: FILE['fold_of_segment'] replaces ONLY the shuffled fold assignment (every segment must be listed); md5 recorded; obs also requires the --r1-out run to have used the same file.
2. twin only: --record-placements (with the ink config; --out is the placements file; stops before any argus3 feature or statistic) and --replay-placements FILE (blank config): the
   accepted placements of the ink run are planted again, same window / unit / try / seed, with NO b-match test of their own; what cannot be reproduced exactly is listed.
Without the new flags every line that runs is the parent's."""
import hashlib
S = 'LABS/first_painters/code/'; m5 = lambda s: hashlib.md5(s.encode()).hexdigest()
def load(f, md5): t = open(S + f).read(); assert m5(t) == md5, (f, 'parent md5'); return t
def rep(t, a, b): assert t.count(a) == 1, (t.count(a), a[:90]); return t.replace(a, b)
SH = "SEGS = sorted({j['seg'] for j in WJ.values()}); _s = list(SEGS); random.Random(f'READERWORK8-R1|{A.split_tag}').shuffle(_s)\nFOLD = {s: i % 2 for i, s in enumerate(_s)}; WF ="
NW = """SEGS = sorted({j['seg'] for j in WJ.values()}); _s = list(SEGS); random.Random(f'READERWORK8-R1|{A.split_tag}').shuffle(_s)
FOLD = {s: i % 2 for i, s in enumerate(_s)}; FJ_MD5 = None
if A.folds_json:
    _fj = open(A.folds_json, 'rb').read(); FJ_MD5 = hashlib.md5(_fj).hexdigest(); _fj = json.loads(_fj)['fold_of_segment']
    _ms = [s for s in SEGS if s not in _fj]; assert not _ms, f'--folds-json lacks segments {_ms}'; FOLD = {s: _fj[s] for s in SEGS}; assert all(type(v) is int and v in (0, 1) for v in FOLD.values()), 'folds must be 0 / 1'
WF ="""
PV = "fold_seed=f'READERWORK8-R1|{A.split_tag}', folds=FOLD,"
PN = "fold_seed=None if FJ_MD5 else f'READERWORK8-R1|{A.split_tag}', folds=FOLD, **(dict(folds_json=os.path.abspath(A.folds_json), folds_json_md5=FJ_MD5) if FJ_MD5 else {}),"
BV = "ap.add_argument('--blank-v2', action='store_true')                            # v5b flag (default OFF, pending the checker)\n"
FA = "ap.add_argument('--folds-json', help=\"JSON with fold_of_segment {segment: 0 | 1}: replaces the shuffled fold assignment (nothing else)\")\n"
R1C = "    assert pv['split_tag'] == A.split_tag and pv['windows'] == names, 'r1 OUT: different split tag / windows'\n"
def folds(t): return rep(rep(t, SH, NW), PV, PN)
def obs(t): return rep(rep(folds(t), BV, BV + FA), R1C, R1C + "    assert pv.get('folds_json_md5') == FJ_MD5, 'r1 OUT: different folds'\n")
def twin(t):
    t = rep(t, FA, FA + "ap.add_argument('--record-placements', action='store_true', help='ink run of the pair: --out gets the accepted placements; stops before features and statistics')\nap.add_argument('--replay-placements', help='placements file of the ink run: plant exactly those, no own acceptance test')\n")
    t = rep(t, "if MODE == 'synth': assert all((A.bank, A.sig, A.config, A.gen)), 'synth mode needs --bank --sig --config --gen'\n",
        "if MODE == 'synth': assert all((A.bank, A.sig, A.config, A.gen)), 'synth mode needs --bank --sig --config --gen'\nassert not (A.record_placements and A.replay_placements) and (MODE == 'synth' or not (A.record_placements or A.replay_placements)), 'record / replay: synth mode, one of them'\n")
    t = rep(t, "# ---------------- per-window build ----------------\n", '''# ---------------- pair lock ----------------
PL_REC, PL_IN, PL_BAD, PL_B, PL_MD5 = [], None, [], [], None
PL_KEYS = ('y0', 'x0', 'h', 'w', 'strength', 'src', 'seg', 'rot_deg', 'rot90', 'flip', 'sx', 'sy', 'gen_seed', 'model', 'M_px', 'M_cut_px')
def pl_head(): return dict(split_tag=A.split_tag, windows=names, folds_json_md5=FJ_MD5, folds=FOLD, gen_py_md5=md5f(A.gen), sig_md5=md5f(A.sig), real_index_md5=REALIDX_MD5 if A.real_index else None, blank_v2=A.blank_v2, dry=A.dry, obs_py_md5=md5f(os.path.abspath(__file__)))
def pl_sig(pu_, truth, pm):
    """everything that fixes a placement, apart from the painted pixels"""
    return json.loads(json.dumps(dict(units=[{k: q[k] for k in PL_KEYS if k in q} for q in pu_], truth_md5=hashlib.md5(truth.tobytes()).hexdigest(), mask_md5=hashlib.md5(pm.tobytes()).hexdigest()), default=lambda o: o.item()))
if A.record_placements: a3_add = lambda d, vol: None
if A.replay_placements:
    _pj = json.load(open(A.replay_placements)); PL_MD5 = md5f(A.replay_placements); _h1, _h2 = _pj['head'], json.loads(json.dumps(pl_head()))
    assert _h1 == _h2, ('placements come from a different setup', [k for k in _h2 if _h1.get(k) != _h2[k]])
    _c1, _c2 = _pj['config'], json.loads(json.dumps(gen.cfg_full(SHIP))); _df = {k for k in set(_c1) | set(_c2) if _c1.get(k) != _c2.get(k)}; assert _df <= {'bank', 'bank_index_md5', 'content'}, f'configs differ in {sorted(_df)}'
    PL_IN = {(p['win'], p['unit'], p['try_']): p for p in _pj['placements']}; assert len(PL_IN) == len(_pj['placements'])
def replay_crops(p, pu_, outv, truth, pm, ink128, pap, H, W, st, b_u, rej):
    """The accepted unit and crops of the ink run, taken from outv. Only exact agreement of everything but the pixels counts; b is recorded, not tested."""
    tp = truth.astype(np.float32); lab2, pu = unit_table(tp, pap); ink_all = ink128 | (tp >= 128); why = []; v = next((v for v in pu if v['k'] == p['planted_unit']), None)
    if pl_sig(pu_, truth, pm) != p['sig']: why.append('units / truth / mask')
    if b_u != p['b_unit'] or st != p['st']: why.append('real unit')
    cr = unit_crops(outv, lab2, v, ink_all, H, W, rej) if v is not None else []
    if [[int(a) for a in c[:3]] for c in cr] != [c[:3] for c in p['crops']] or not cr: why.append('crops')
    if why: PL_BAD.append(dict(win=p['win'], unit=p['unit'], try_=p['try_'], st=p['st'], why=why)); return None, []
    bs = [bval(outv, ink_all, cy, cx) for _, cy, cx, _ in cr]; PL_B.append((st, bs[0], p['crops'][0][3], b_u)); return v, [(ci, cy, cx, c, pm[sl(cy, cx)].copy(), bb) for (ci, cy, cx, c), bb in zip(cr, bs)]

# ---------------- per-window build ----------------
''')
    t = rep(t, "                    if any(g_[4] == kk for g_ in got_k): continue\n", "                    if any(g_[4] == kk for g_ in got_k): continue\n                    if PL_IN is not None and (n, u['k'], tr) not in PL_IN: continue\n")
    a = "                    v, crs = planted_crops(n, outv, truth.astype(np.float32), pm, ink128, pap, H, W, st, b_u, rej)\n                    if v is not None:\n"
    t = rep(t, a, "                    if PL_IN is not None: v, crs = replay_crops(PL_IN[(n, u['k'], tr)], pu_, outv, truth, pm, ink128, pap, H, W, st, b_u, rej)\n                    else: v, crs = planted_crops(n, outv, truth.astype(np.float32), pm, ink128, pap, H, W, st, b_u, rej)\n                    if v is not None:\n"
        "                        if A.record_placements: PL_REC.append(dict(win=n, unit=u['k'], place=kk, try_=tr, st=st, planted_unit=int(v['k']), b_unit=b_u, sig=pl_sig(pu_, truth, pm), crops=[[int(ci), int(cy), int(cx), bb, hashlib.md5(c.tobytes()).hexdigest()] for ci, cy, cx, c, _, bb in crs]))\n")
    t = rep(t, "assert all('_a3' in d for d in data)\nif TPG:", '''if A.record_placements:
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); _cn = {st: dict(placements=sum(p['st'] == st for p in PL_REC), crops=sum(len(p['crops']) for p in PL_REC if p['st'] == st), units=len({(p['win'], p['unit']) for p in PL_REC if p['st'] == st})) for st in BINS}
    with open(A.out, 'w') as _f: json.dump(dict(status='DRY' if A.dry else 'PLACEMENTS', head=pl_head(), config=gen.cfg_full(SHIP), config_md5=gen.cfg_md5(SHIP), bank_index_md5=BANK_INDEX_MD5, counts=_cn, matching=MATCH, per_window=REJ, placements=PL_REC), _f, indent=1, default=lambda o: o.item())
    print('PLACEMENTS', json.dumps(_cn), md5f(A.out), 'timings', json.dumps({k: round(v, 1) for k, v in TIM.items()}), flush=True); sys.exit(0)
PAIR = None
if PL_IN is not None:
    _ok = {(d['win'], int(d['real_uid'].split('|')[-1]), d['try_']) for d in data if d['kind'] == 'synth'}; _seen = {(b['win'], b['unit'], b['try_']) for b in PL_BAD}
    PL_BAD += [dict(win=k[0], unit=k[1], try_=k[2], st=p['st'], why=['never reached']) for k, p in PL_IN.items() if k not in _ok and k not in _seen]
    PAIR = dict(placements_file=os.path.abspath(A.replay_placements), placements_md5=PL_MD5, n_placements=len(PL_IN), n_replayed=len(_ok), not_replayed=PL_BAD,
                first_crop_b_REPORT_ONLY={st: dict(n=sum(x[0] == st for x in PL_B), mean_twin_minus_ink=float(np.mean([x[1] - x[2] for x in PL_B if x[0] == st])) if any(x[0] == st for x in PL_B) else None, n_twin_outside_b_tol=sum(x[0] == st and abs(x[1] - x[3]) > B_TOL for x in PL_B)) for st in BINS})
    print('PAIR LOCK', len(_ok), 'of', len(PL_IN), 'placements replayed; not replayed:', PL_BAD, flush=True)
assert all('_a3' in d for d in data)
if TPG:''')
    return rep(t, "    cues_raw_real_vs_synth=RAW_OUT, percrop_cues=PERCROP,\n", "    cues_raw_real_vs_synth=RAW_OUT, percrop_cues=PERCROP, **(dict(pair_lock=PAIR) if PAIR else {}),\n")
RA = "ap.add_argument('--windows'); ap.add_argument('--dry', action='store_true')\n"
O = {'obs_v5e.py': obs(load('obs_v5d.py', 'e3731f335b96fb789e9128b325cf590d')), 'obs_twin_v5e.py': twin(obs(load('obs_twin_v5d.py', '2cf06c1c8c768f93eeff04b874696d90'))),
     'r1_v4.py': folds(rep(load('r1_v3.py', '38d5b98c705393e9fdd06a86b3d3cc8c'), RA, RA + FA))}
for f, t in O.items(): compile(t, f, 'exec'); open(S + f, 'w').write(t); print(f, m5(t))
