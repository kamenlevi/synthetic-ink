"""Reads cgen v5's checks A-D. Written and filed before any v5 output is opened. Bars: the very ROWS list of read_v41_clean.py (5da4c498) = DESIGN.md e53e2e63; the judge the test rulesa-2c (4dcdcc55); DESIGN_V5.md 3c075f9c. No bar is changed.

       read_v5.py --mock POD_F0 POD_F1 OUT.txt      smoke or made-up folders only; every block of the output says MOCK
REFUSES (exit 3, no measured value is printed): status other than OK; a kit, code or file md5 that is not the filed one; smoke or dry runs; a checkpoint that is not at its planned last step; a w that pickw did not freeze
(record missing, dry, made from another final.pt, another inner list, a window outside the list or on skip, or a w that check5.choose does not give on the recorded curve).
Items: each ROWS file's items are compared with LIST_3e3.json first. If they differ, A cannot pass, and the statement about the CNN's power is not made at all (guarded by an assert on the final text).
Every statistic is check5.pool's own, run here on both ROWS files: model 0, model 1, pooled. Units = surface components (of the letter for B, C, D; of the blank spot for A). No judge (argus3), no other ink reader.
Verdict of a check (it needs model 0, model 1 AND pooled, every bin; ink bars: mid and strong only):
  PASS = every bar met. FAIL = some bar is missed by the point value too, or a veto fires. NOT PASSED (inconclusive) = the only misses are values whose point meets the bar while the CI is too wide, or that have no CI.
  A, in this order: a veto or ratio FAIL; else UNINFORMATIVE if a detector control misses (paste CI low > .90, taper paste CI low > .80, per model and pooled) or the items differ; else inconclusive / PASS.
  Detector veto: pooled only, every bin. B, C, D: if A is not a PASS, they are never shown as a pass; the line says what their own bars give."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '4'); os.environ.pop('CGEN5_CFG', None)
import contextlib, glob, hashlib, io, json, re, sys, tempfile, types
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); S = os.path.dirname(os.path.dirname(H)); KIT = f'{S}/data/cgen5/kit'; A8 = 'LABS/READERWORK/ds'
def m5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
PIN = {f'{KIT}/MANIFEST.json': '191d5635fce41db4fd64775927bb5da3', f'{S}/data/cgen5/LIST_3e3.json': 'f7346eb77d352076d1fbfc9aafe8b86c', f'{S}/code/cgen4/DESIGN_V5.md': '3c075f9c0267a3ba9c8490aa447840cb', f'{S}/code/cgen4/DESIGN.md': 'e53e2e6354c647866ecb6f4f84e6f276',
       f'{S}/code/cgen4/read_v41_clean.py': '5da4c498506e056bbcd9eb0f1467c499', f'{S}/data/cgen4/read2/BARS_V41.txt': '3b10cc82', f'{S}/data/cgen5/real/REAL_ROWS.json': '5302f9b7', f'{A8}/LIST_b0c.json': '1da6cdbcf57055debbbb2dcf4c488542'}
for p, h in PIN.items(): assert m5(p).startswith(h), f'not the filed file: {p}'
FILED = json.load(open(f'{KIT}/MANIFEST.json')); assert all(m5(f'{KIT}/{n}') == h for n, h in FILED.items()), 'the kit on disk is not the filed kit'
assert all(m5(f'{H}/{n}') == FILED[n] for n in ('cg5.py', 'check5.py', 'detector5.py', 'CFG5.json')), 'code/cgen4 differs from the filed kit'
import numpy as np, cv2; cv2.setNumThreads(1)
import check5, detector5 as det, read_v41_clean as old
BARS, val, has, fm = old.ROWS, old.val, old.has, old.fm; BINS = check5.BINS + ('all',); MODELS = {'model 0': (0,), 'model 1': (1,), 'pooled': (0, 1)}; CFG = check5.cg4.CFG
MF = json.load(open(f'{KIT}/MANIFEST_V5.json')); SPOTS = json.load(open(f'{S}/data/cgen5/LIST_3e3.json')); REAL = json.load(open(f'{S}/data/cgen5/real/REAL_ROWS.json'))['rows']
RES = {s for v in json.load(open(f'{A8}/LIST_b0c.json'))['reserved'].values() for s in v}; assert not any(q['seg'] in RES for q in MF['windows'])
INNER = {f: set(MF['inner'][str(f)]['windows']) for f in (0, 1)}; veto = lambda v: has(v) and v[1] <= .5 and v[0] <= .55
class Refuse(Exception): pass
# ---------------------------------------------------------------- gate
def ckpt(p):
    """"""
    import torch, numpy._core.multiarray as ma
    ok = [(ma._reconstruct, 'numpy._core.multiarray._reconstruct'), (ma._reconstruct, 'numpy.core.multiarray._reconstruct'), (ma.scalar, 'numpy._core.multiarray.scalar'), (ma.scalar, 'numpy.core.multiarray.scalar'), np.ndarray, np.dtype, *(type(np.dtype(t)) for t in ('f4', 'f8', 'i4', 'i8', 'u1', 'bool'))]
    with torch.serialization.safe_globals(ok): return torch.load(p, map_location='cpu', weights_only=True)
norm = lambda q: json.loads(json.dumps(q))
def gate(folder, mock=False):
    """-> dict(f, rows path, w record, same items, notes). Real mode: raises Refuse with every reason found. Mock mode: the reasons are kept and printed"""
    h = glob.glob(f'{folder}/**/RESULT_POD5.json', recursive=True); bad, notes = [], []
    if len(h) != 1: raise Refuse(f'{folder}: {len(h)} RESULT_POD5.json files, need exactly one')
    O = os.path.dirname(h[0]); R = json.load(open(h[0])); need = lambda c, t: None if c else bad.append(t)
    if R.get('status') != 'OK': raise Refuse(f"{folder}: status {R.get('status')}")
    f = R['fold']; st = {k: v['rc'] for k, v in R['steps'].items()}; rp, cp, jp = f'check/ROWS_{f}.npz', f'fold{f}/final_w.pt', f'{O}/fold{f}/final_w.json'
    need(R['job'] == f'cgen5-f{f}' and f in (0, 1), 'job name'); need(not R.get('smoke', True), 'smoke run'); need(not R.get('mock'), 'made-up folder'); need(R.get('kit') == FILED, 'the pod ran another kit than the filed one')
    need(all(st.get(k) == 0 for k in ('selftest', 'train', 'pickw', 'rows')), f'step return codes {st}')
    out = R['out_md5']; here = {n: m5(f'{O}/{n}') for n in out if os.path.exists(f'{O}/{n}')}; wrong = [n for n in here if here[n] != out[n]]; need(not wrong, f'file md5 differs from RESULT_POD5.json: {wrong}')
    if [n for n in out if n not in here]: notes.append(f'model {f}: not copied back: {[n for n in out if n not in here]}')
    if not (rp in here and cp in here and os.path.exists(jp)): raise Refuse(f'{folder}: ROWS, final_w.pt or final_w.json is missing')
    if wrong: raise Refuse(f'{folder}: ' + '; '.join(bad))                                     # a damaged file is not parsed, in mock mode either
    z = np.load(f'{O}/{rp}'); one = lambda k: z[k].item(); C = ckpt(f'{O}/{cp}'); c = C['cfg']; w = C.get('w_record')
    need(not bool(one('dry')), 'dry ROWS'); need(int(one('fold')) == f, 'ROWS fold'); need(str(one('ckpt_md5')) == here[cp], 'ROWS were made from another checkpoint')
    need(int(one('ckpt_step')) == C['step'] == c['steps'] == CFG['steps'], f"checkpoint step {C['step']}, planned {CFG['steps']}"); need(int(one('gen_steps')) == CFG['sampler_steps'] and str(one('solver')) == 'midpoint', 'sampler')
    need(all(str(one(k)) == FILED[n] for k, n in (('cg4_md5', 'cg5.py'), ('check_md5', 'check5.py'), ('detector_md5', 'detector5.py'), ('manifest_md5', 'MANIFEST_V5.json'))), 'ROWS: code md5s are not the filed ones')
    need(all(c.get(k) == FILED[n] for k, n in (('cfg5_md5', 'CFG5.json'), ('cg4_md5', 'cg5.py'), ('train_md5', 'train5.py'), ('manifest_md5', 'MANIFEST_V5.json'))), 'checkpoint: code or settings md5s are not the filed ones')
    need(c['fold'] == f and set(c['wins']) == {q['win'] for q in MF['windows'] if q['fold'] == f and q['part'] == 'train'}, 'training windows are not the filed list')
    if not w: raise Refuse(f'{folder}: no w record in the checkpoint: w was not frozen by pickw')
    need(not w['dry'], 'w was picked in a dry run'); need(w['source_ckpt_md5'] == R['final_md5'] == out.get(f'fold{f}/final.pt'), 'w was picked on another final.pt'); need(w['steps'] == CFG['sampler_steps'] and norm(w['grid']) == CFG['w_grid'], 'w: steps or grid')
    need(w['inner_list_md5'] == MF['inner'][str(f)]['list_md5'] and w.get('inner_skipped') == CFG['inner_skip'] and set(w['windows']) <= INNER[f] - set(CFG['inner_skip']), 'w: inner windows are not the filed list')
    need(norm(w) == json.load(open(jp)), 'final_w.json differs from the record in the checkpoint'); need(float(w['w']) == float(C['w']) == float(one('w')) == float(R['w']['w']), 'w differs between checkpoint, ROWS and RESULT')
    need((w['w'], w['why']) == check5.choose({q: w['curve'][q]['both']['new spot'] for q in check5.GRID}), 'w is not what check5.choose gives on the recorded curve')
    meta = json.loads(str(one('meta'))); same = meta == SPOTS[str(f)]; need(all([q[k] for q in meta] == list(map(str, z[n])) for k, n in ((0, 'st'), (1, 'seg'), (2, 'bseg'), (3, 'letter_win'), (8, 'spot_win'), (9, 'labels'))), 'ROWS columns disagree with their own item list')
    need(not any(q[k] in INNER[0] | INNER[1] | set(c['wins']) for q in meta for k in (3, 8)), 'an inner or training window is among the held-out items')
    if bad and not mock: raise Refuse(f'{folder}: ' + '; '.join(bad))
    return dict(f=f, rows=f'{O}/{rp}', n=len(meta), w=norm(w), same=same, notes=notes, bad=bad, rows_md5=here[rp], ckpt_md5=here[cp], check=f'{O}/check/CHECK_{f}.json')
# ---------------------------------------------------------------- statistics
def pools(G, tmp, nb, labels=True):
    """check5.pool on the ROWS files themselves; then, report-only, on the letters of one label resolution"""
    def run(paths):
        with contextlib.redirect_stdout(io.StringIO()): check5.pool(types.SimpleNamespace(rows=paths, out=f'{tmp}/p.json', nb=nb))
        return json.load(open(f'{tmp}/p.json'))
    sub = {}; R = {n: run([G[f]['rows'] for f in fs]) for n, fs in MODELS.items()}
    if not labels: return R, None
    for l in ('D1', 'fresh'):
        for f in (0, 1):
            z = np.load(G[f]['rows']); k = z['labels'] == l; p = sub[l, f] = f'{tmp}/{l}_{f}.npz'; np.savez(p, **{n: z[n][k] if n in ('prof', 'sc', 'st', 'seg', 'bseg', 'labels') or n.startswith('cnn_') else z[n] for n in z.files if not n.startswith('mem_')})
    return R, {l: {n: run([sub[l, f] for f in fs]) for n, fs in MODELS.items()} for l in ('D1', 'fresh')}
def state(v, f, t):
    """met | miss (the point value misses as well, or a veto) | open (point meets the bar, CI too wide, or no CI)"""
    if f(v): return 'met'
    if not t.startswith('|') and not has(v): return 'open'
    if v is None or v[0] is None: return 'open'
    q = re.fullmatch(r'CI in ([\d.]+)-([\d.]+)', t)
    if q: return 'open' if float(q[1]) <= v[0] <= float(q[2]) else 'miss'
    q = re.fullmatch(r'CI low >=? ([\d.]+)', t); return 'open' if q and v[0] > float(q[1]) else 'miss'
def look2():
    """CLEAN column of look 2 (v4.1): (model, bin, check, name) -> text. Other letters, other spots, r = 8"""
    o, k = {}, None
    for x in open(f'{S}/data/cgen4/read2/BARS_V41.txt'):
        q = re.match(r'== (model \d|pooled) (\w+):', x)
        if q: k = q.groups()
        elif k and len(x) > 86 and not x.startswith(' '): o[(*k, x[:11].strip(), x[11:31].strip())] = x[59:86].strip()
    return o
def verdicts(R, same):
    """-> per check (state, every deciding row); rows = (check part, model, bin, name, value, state)"""
    E = [(x, n, b, nm, val(R[n], b, s, k), state(val(R[n], b, s, k), f, t)) for n in MODELS for b in BINS for x, nm, s, k, f, t in BARS]; dv = []
    for n in MODELS:
        for b in BINS:
            D = R[n]['A_detector'][b]; dv += [('detector control', n, b, v, D[v], 'met' if has(D[v]) and D[v][1] > det.BAR[v] else 'miss') for v in ('paste', 'ptaper')]
            if n == 'pooled': dv.append(('detector veto', n, b, 'painted blank AUC', D['blank0'], state(D['blank0'], veto, 'veto')))
    part = lambda *xs: [e for e in E + dv if e[0] in xs and not (e[0] in ('B ink', 'C ink') and e[2] not in ('mid', 'strong'))]; V = {}
    for c, xs in (('A', ('A', 'detector veto')), ('B', ('B ink', 'B texture', 'B tails')), ('C', ('C ink', 'C texture')), ('D', ('D',))):
        r = part(*xs); s = {e[5] for e in r}; v = 'FAIL' if 'miss' in s else 'NOT PASSED (inconclusive)' if 'open' in s else 'PASS'
        if c == 'A' and v != 'FAIL' and (not same or any(e[5] != 'met' for e in part('detector control'))): v = 'UNINFORMATIVE (not a pass)'
        V[c] = v, r
    flags = {n: [b for b in BINS if has(R[n]['A_detector'][b]['blank0']) and not veto(R[n]['A_detector'][b]['blank0']) and (veto(R[n]['A_detector'][b]['other']) or same and veto(REAL[n][b]['other']))] for n in ('model 0', 'model 1')}
    return V, E, dv, flags
PRED = dict(inner={('mid', 'in place'): .60, ('strong', 'in place'): .65, ('mid', 'new spot'): .55, ('strong', 'new spot'): .55}, held={('mid', 'in place'): .90, ('strong', 'in place'): .85, ('mid', 'new spot'): .90, ('strong', 'new spot'): .85})
def weak(w):
    """filed text: at w = 1, inner windows, mid + strong: new spot below .45, or in place above new spot by more than .20 -> the wide hidden area did NOT fix the weak ink"""
    q = w['curve']['1']['both']; a, b = q['in place'][0], q['new spot'][0]; return a, b, b < .45 or a - b > .20
def control_d(G, fs):
    z = [np.load(G[f]['rows']) for f in fs]; c, r = (np.concatenate([q[k] for q in z]) for k in ('mem_ctl', 'mem_real')); return float(np.median(c)), float(np.percentile(r, 5))
# ---------------------------------------------------------------- report
def report(G, tmp, mock=False, nb=1000):
    R, L_ = pools(G, tmp, nb); same = all(G[f]['same'] for f in (0, 1)); V, E, dv, flags = verdicts(R, same); T = []; tag = 'MOCK, NOT A RESULT | ' if mock else ''; P = lambda *a: T.append(tag + ' '.join(map(str, a)) if a and str(a[0]).strip() else '')
    P(f"cgen v5, checks A-D on the held-out letters. Reader {m5(os.path.abspath(__file__))}, kit MANIFEST {PIN[f'{KIT}/MANIFEST.json'][:8]}. Bars unchanged.")
    for c, name in (('A', 'painted blank papyrus'), ('B', 'ink painted in place'), ('C', 'ink painted at a new spot'), ('D', 'memorisation')):
        v, r = V[c]; by = lambda s: sum(e[5] == s for e in r); t = f"{len(r)} bars: {by('met')} met, {by('miss')} missed, {by('open')} with a CI too wide or no CI"
        if c != 'A' and V['A'][0] != 'PASS': v = f"NOT READ AS A PASS, because check A is {V['A'][0]} | its own bars: " + ('all met' if v == 'PASS' else v)
        P(f'{c} {name:27s}: {v} | {t}')
        if c in 'BC': P('    ' + ' | '.join(f"{x}: {sum(e[5] == 'met' for e in r if e[0] == x)} of {sum(e[0] == x for e in r)}" for x in dict.fromkeys(e[0] for e in r)))
    for n, b in flags.items():
        if b: P(f"{n}: painted papyrus detectable (cells {', '.join(b)}; report-only)")
    if not any(flags.values()): P('No model has a cell where the detector finds painted papyrus but accepts untouched papyrus.')
    for f in (0, 1): a, b, no = weak(G[f]['w']); P(f"The wide hidden area did not fix the weak ink, model {f}: {'YES' if no else 'NO'} (w = 1, inner windows, mid + strong: in place {a:.2f}, new spot {b:.2f})")
    P('w: ' + ', '.join(f"model {f}: {G[f]['w']['w']} ({G[f]['w']['why']})" for f in (0, 1)) + (' | at least one w is at the grid edge' if any(float(G[f]['w']['w']) == max(check5.GRID) for f in (0, 1)) else ''))
    P('Items: both models used the filed held-out letters and spots (LIST_3e3.json f7346eb7).' if same else 'ITEMS DIFFER from the filed held-out list (LIST_3e3.json f7346eb7): ' + ', '.join(f'model {f}' for f in (0, 1) if not G[f]['same']) + '. A cannot pass, and nothing is said about the power of the CNN.')
    for f in (0, 1):
        P(f"model {f}: trained on fold {f}, {G[f]['n']} letters | ROWS {G[f]['rows_md5']} | final_w.pt {G[f]['ckpt_md5']}"); [P(x) for x in G[f]['notes']]
        if G[f]['bad']: P(f'model {f}: outside mock mode this folder is REFUSED:', '; '.join(G[f]['bad']))
        if os.path.exists(G[f]['check']): c = json.load(open(G[f]['check'])); d = [abs(p - q) for n_ in [f'model {f}'] for b in BINS for x, nm, s, k, *_ in BARS for p, q in zip(val(R[n_], b, s, k) or [], val(c, b, s, k) or []) if p is not None and q is not None]; P(f"model {f}: the pod's own table and this one, {'different number of bootstrap draws' if mock else 'largest difference'}: {max(d, default=0):.4f}")
    P(''); P('######## A: the 17-statistic detector and the CNN, every cell'); P('Detector bars: paste CI low > .90, taper paste CI low > .80 (else A is UNINFORMATIVE). Veto, POOLED rows only: painted blank CI low <= .50 and point <= .55; * = misses its bar. A model row stands beside its own real-vs-real row.')
    P(f"{'':16s}{'n':>4s}{'G spots':>8s}  {'painted blank':25s}{'real vs real':25s}{'real vs real, filed':25s}{'paste':25s}{'taper paste':25s}"); star = lambda v, ok: fm(v) + ('' if ok else ' *'); far = 0
    for n in MODELS:
        for b in BINS:
            D = R[n]['A_detector'][b]; Q = REAL[n][b]; P(f"{n + ' ' + b:16s}{D['n']:4d}{D['G']:8d}  {star(D['blank0'], veto(D['blank0'])):25s}{star(D['other'], veto(D['other'])):25s}{star(Q['other'], veto(Q['other'])) if same else 'other items':25s}" + ''.join(f"{star(D[v], has(D[v]) and D[v][1] > det.BAR[v]):25s}" for v in ('paste', 'ptaper')) + ('decides' if n == 'pooled' else 'report-only, control decides'))
            if same: far = max([far] + [abs(p - q) for v in ('other', 'paste', 'ptaper') for p, q in zip(D[v][:3 if nb == 1000 else 1], Q[v]) if p is not None and q is not None])
    if same: P(f'Largest difference between the pod\'s real-papyrus rows and the filed ones: {far:.4f}' + (' (LARGER THAN .005: the pod measured real papyrus differently; look into it)' if far > .005 else ''))
    P(''); P('CNN, per cell. It is a veto only: CI low <= .50 and point <= .55, per model and pooled. It is never evidence of realism. Its own control: paste CI low > .55.'); cell = {(e[1], e[2], e[0]): e for e in E if e[3] in ('CNN AUC', 'paste CNN AUC')}; no = []
    for n in MODELS:
        for b in BINS:
            a, c = cell[n, b, 'A'], cell[n, b, 'A control']; ok = c[5] == 'met'; hit = a[5] != 'met'; no += [] if ok else [f'{n} {b}']
            t = ('no value' if not has(a[4]) else 'DETECTED, the veto fires' if hit else 'no detection') + (', power certified' if same and ok else ', power NOT certified' if same else ''); P(f'{n + " " + b:16s}painted blank {star(a[4], not hit):25s}paste {star(c[4], ok):25s}{t}')
    P('What a pass of A means: the ratios and the 17-statistic detector find no difference between painted and untouched papyrus.' + ((' It says nothing about patterns outside these statistics in the cells where the CNN\'s power is not certified: ' + (', '.join(no) if no else 'none') + '.') if same else ' It says nothing about other patterns.'))
    P(''); P('######## w on the inner windows (CT statistics only; painted minus no-ink, as a share of real ink; [CI])')
    for f in (0, 1):
        w = G[f]['w']; C = w['curve']; g1 = C['1']; P(f"model {f}: chosen w = {w['w']} ({w['why']}){' -> at the grid edge' if float(w['w']) == max(check5.GRID) and 'grid edge' not in w['why'] else ''} | {w['items']} letters in {len(w['windows'])} inner windows | " + ', '.join(f"{b} n {g1[b]['n']} G {g1[b]['G']}" for b in ('mid', 'strong', 'both') if b in g1)); P(f"{'  w':6s}" + ''.join(f"{b + ', ' + k:27s}" for k in ('in place', 'new spot') for b in ('mid', 'strong', 'mid+strong')))
        for q in C: P(f"  {q:4s}" + ''.join(f"{fm((C[q].get(b) or {}).get(k)):27s}" for k in ('in place', 'new spot') for b in ('mid', 'strong', 'both')) + ('<- chosen' if float(q) == float(w['w']) else ''))
    P(''); P('######## Filed predictions beside the measured values'); eff = lambda n, b, k: (R[n]['bins'][b].get('ink_effect') or {}).get(k); inn = lambda f, b, k: (G[f]['w']['curve']['1'].get(b) or {}).get(k); yn = lambda v, p: 'prediction inside the CI: ' + ('yes' if v[1] <= p <= v[2] else 'no') if has(v) else 'no CI'
    for (b, k), p in PRED['inner'].items(): [P(f'w = 1, inner windows   {b:7s}{k:9s} predicted {p:.2f} | model {f} {fm(inn(f, b, k)):24s} {yn(inn(f, b, k), p)}') for f in (0, 1)]
    for (b, k), p in PRED['held'].items(): [P(f'chosen w, held-out fold {b:7s}{k:9s} predicted {p:.2f} | {n:7s} {fm(eff(n, b, k)):24s} {yn(eff(n, b, k), p)}') for n in MODELS]
    P('Rule: the wide hidden area did NOT fix the weak ink if, at w = 1 on the inner windows (mid + strong), the new spot stays below .45, or in place exceeds new spot by more than .20.')
    for f in (0, 1): a, b, x = weak(G[f]['w']); P(f"model {f}: in place {a:.3f}, new spot {b:.3f}, difference {a - b:.3f} -> the wide hidden area did not fix the weak ink: {'YES' if x else 'NO'}" + (f" (w = {G[f]['w']['w']}: any ink strength near 1 is then credited to guidance)" if x and float(G[f]['w']['w']) > 1 else ''))
    P(''); P('######## D, planted near-copy as control (its median distance must lie below the 5th percentile of real papyrus; not a bar)')
    for n, fs in MODELS.items(): c, r = control_d(G, fs); P(f"{n:8s} near-copy {c:.3f}, real 5th percentile {r:.3f}: {'found' if c < r else 'NOT FOUND, D has shown no power here'}")
    O2 = look2(); P(''); P("######## Every bar. 'v5' decides. The label columns split the letters by where their labels come from, report-only. LOOK 2 = v4.1, OTHER ITEMS, narrower halo (r = 8): no like-for-like comparison. * = misses its bar; n/a never meets one.")
    for n in MODELS:
        for b in BINS:
            B, Q = R[n]['bins'][b], {l: L_[l][n]['bins'][b] for l in L_}; P(''); P(f"== {n} {b}: n {B['n']}, G letters {B.get('n_seg', 'n/a')}, G spots {R[n]['A_detector'][b]['G']} | " + ', '.join(f"{t}: n {Q[l]['n']}, G letters {Q[l].get('n_seg', 'n/a')}" for l, t in (('D1', 'full-size labels'), ('fresh', '1/8-preview labels')))); P(f"{'':11s}{'':20s}{'bar':28s}{'v5':27s}{'full-size labels':27s}{'1/8-preview labels':27s}LOOK 2 v4.1 (OTHER ITEMS)")
            for x, nm, s, k, f, t in BARS:
                v = val(R[n], b, s, k); lab = [val(L_[l][n], b, s, k) if x[0] in 'BC' else None for l in L_]; bind = x not in ('A taper', 'A control') and not (x in ('B ink', 'C ink') and b not in ('mid', 'strong'))
                P(f"{x:11s}{nm:20s}{t:28s}{fm(v) + ('' if f(v) else ' *'):27s}" + ''.join(f"{fm(q) + ('' if f(q) else ' *') if x[0] in 'BC' else '-':27s}" for q in lab) + f"{O2.get((n, b, x, nm), 'n/a'):27s}" + ('' if bind else 'not deciding'))
            for k in ('in place', 'new spot'): P(f"{'report-only':11s}{'ink effect ' + k:20s}{'share of real ink':28s}{fm(eff(n, b, k)):27s}" + ''.join(f"{fm((L_[l][n]['bins'][b].get('ink_effect') or {}).get(k)):27s}" for l in L_) + O2.get((n, b, 'report-only', 'ink effect ' + k), 'n/a'))
    P(''); P('######## Deciding bars that are not met')
    for c in 'ABCD': [P(f'{c} | {e[0]} | {e[1]} {e[2]} | {e[3]} {fm(e[4])} | ' + ('missed' if e[5] == 'miss' else 'CI too wide, or no CI')) for e in V[c][1] if e[5] != 'met']
    [P(f'A | {e[0]} | {e[1]} {e[2]} | {e[3]} {fm(e[4])} | control missed') for e in dv if e[0] == 'detector control' and e[5] != 'met']
    t = '\n'.join(T) + '\n'; assert same or 'certif' not in t.lower(), 'items differ: the word must not appear'; return t, dict(V=V, E=E, dv=dv, flags=flags, R=R, L=L_, same=same)
def main(a, mock, nb=1000):
    G = {}; bad = []
    for d in a[:2]:
        try: g = gate(d, mock); G[g['f']] = g
        except Refuse as e: bad.append(str(e))
    if not bad and set(G) != {0, 1}: bad.append('need one folder of model 0 and one of model 1')
    if bad: print('REFUSED, no measured value is printed:'); [print(' -', b) for b in bad]; return 3, None
    with tempfile.TemporaryDirectory() as tmp: t, D = report(G, tmp, mock, nb)
    open(a[2], 'w').write(t); print(t); print(a[2], m5(a[2])); return 0, D
if __name__ == '__main__':
    av = sys.argv[1:]; mock = '--mock' in av; av = [x for x in av if x != '--mock']; assert len(av) == 3, __doc__; sys.exit(main(av, mock)[0])
