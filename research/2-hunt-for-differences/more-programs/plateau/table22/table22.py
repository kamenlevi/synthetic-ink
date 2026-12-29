"""lab plateau: TABLE v2.2 (the test rules(b) f0654c6d; NOTES_PLATEAU e92723ca step (b); ADDENDUM_TABLE22.md) = TABLE v2.1 UNCHANGED + depth rows at E4 offsets -6..-2 and +3..+6
(v2.1 already has -1..+2) + the integrated-dose row (sum over -6..+4). Beside, not graded: the papyrus-side sum -6..-2. Decided before any FE5; NOT retroactive (FE3's filed words stand).
Imports lab difftable's difftable.py 1b560b63 UNCHANGED (md5-pinned; its est / diff_iv / paired_iv / version / table). Real side: lab depth's DEPTH.json 9d1731fe 'prof' (own - NEAR 1, log mean over K)
at round(E4) + offset, which equals basics.real's E4 depth exactly (asserted: v2.1's bands at -1..+2 and BANDS_v2's E4 profile at -3..+6 reproduce to 0). Bands: (199) t form (difftable.est).
Paint side: difftable.version / view_stats with basics.OFFS widened to -6..+8 at run time (monkeypatch, no file edit); every v2.1 row and every view's -3..+8 depth must reproduce the filed TABLE_<ref>_<seed>.json exactly.

       table22.py controls                               (once -> out/CONTROLS_v22.json / .txt)
       table22.py smoke MODULE.py MODE                (plumbing, no statistic)
       table22.py score MODULE.py MODE TAG --seed S --ref FILEDTAG   (once per TAG -> out/TABLE22_<TAG>.json / .txt)
CPU, nice >= 15, 3 threads; a 10 s guard stops with no output if free + inactive < 16 GB, swap > start + .5 GB, or RSS > TABLE22_RSS_MAX (default 5.0 GB)."""
import os, sys
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '3'
import json, time, argparse, hashlib, threading, subprocess, resource, importlib.util
import numpy as np
LB = 'LABS/'; HERE = f'{LB}/plateau/table22'; OUT = f'{HERE}/out'; DTF = f'{LB}/difftable/difftable.py'; CHECKED = f'{HERE}/CHECKED_EXT2_TABLE22.txt'
PIN = {DTF: '1b560b6327e3d17584551c0b7872dca0', f'{LB}/depth/out/DEPTH.json': '9d1731fe98777b3928249e9ae90ab115', f'{LB}/difftable/out/BANDS_v2.json': '0010df1472b5b35433a8fdff1a018daa',
       f'{LB}/difftable/out/CONTROLS_v2.json': '6d50167bcb5f8905f0a3ff69eee04e8c'}
DRY = os.environ.get('TABLE22_DRY')          # dry mode: a made-up DEPTH-format json; outputs to dry/; no CHECKED needed; the source check is skipped
if DRY: OUT = f'{HERE}/dry'
SWAP0_MB = float(os.environ.get('TABLE22_SWAP0_MB', '9087')); RSS_MAX = float(os.environ.get('TABLE22_RSS_MAX', '5.0'))          # score needs ~5.3 GB (v2.1's filed runs): 6.0 only on the lead's written yes
NEWOFF = [-6, -5, -4, -3, -2, 3, 4, 5, 6]; OFF13 = list(range(-6, 7)); PAP = list(range(-6, -1)); CORE = [-1, 0, 1, 2]; INT = list(range(-6, 5))
def RN(o): return f'depth o={o:+d} (E4)'
RINT = 'integrated dose (depth sum -6..+4, E4)'; RPAP = 'papyrus-side sum (depth -6..-2, E4) [BESIDE, not graded]'
GRADED = [RN(o) for o in NEWOFF] + [RINT]; ALLNEW = GRADED + [RPAP]
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x, code=1): print('REFUSED / STOP: ' + x, flush=True); os._exit(code)
def mem():
    o = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout; d = {}
    for l in o.splitlines():
        if ':' in l:
            k, v = l.split(':', 1); v = v.strip().rstrip('.')
            if v.isdigit(): d[k.strip()] = int(v)
    s = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
    return (d.get('Pages free', 0) + d.get('Pages inactive', 0)) * 16384 / 2 ** 30, float(s.split('used = ')[1].split('M')[0])
def guard_once():
    fr, sw = mem(); rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    if fr < 16: stop(f'YIELD: free + inactive {fr:.1f} GB < 16; no output written', 3)
    if sw > SWAP0_MB + 512: stop(f'YIELD: swap {sw:.0f} MB > start {SWAP0_MB:.0f} + 512; no output written', 3)
    if rss > RSS_MAX: stop(f'RSS {rss:.1f} GB > {RSS_MAX}; no output written', 3)
def guard_loop():
    while True: guard_once(); time.sleep(10)
for f_, m_ in PIN.items(): md5f(f_) == m_ or stop(f'{f_} is not {m_}')
_sp = importlib.util.spec_from_file_location('difftable', DTF); DT = importlib.util.module_from_spec(_sp); sys.modules['difftable'] = DT; _sp.loader.exec_module(DT)          # its __main__ does not run
def checked():
    me = md5f(os.path.abspath(__file__))
    if DRY: return me
    os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_TABLE22.txt does not name table22.py {me}'); return me
# ---------------------------------------------------------------- real per-letter values
def real_rows():
    """per letter: depth at E4 offsets -6..+6 (DEPTH.json prof at round(E4) + o; nan outside layers 0..16), the integrated dose (sum -6..+4, nan unless all 11 finite) and the papyrus-side sum (-6..-2, nan unless all 5 finite)"""
    R = json.load(open(DRY or f'{LB}/depth/out/DEPTH.json'))['real']; pl = np.array([o['place'] for o in R]); A = np.full((len(R), 13), np.nan)
    for i, o in enumerate(R):
        r = int(np.rint(o['E4']))
        for j, of in enumerate(OFF13):
            if 0 <= r + of < 17: A[i, j] = o['prof'][r + of]
    return A, pl
def rowvals(A):
    """profile matrix (n, 13 offsets -6..+6) -> {row: per-item values}"""
    D = {RN(o): A[:, OFF13.index(o)] for o in OFF13}; ji = [OFF13.index(o) for o in INT]; jp = [OFF13.index(o) for o in PAP]
    D[RINT] = A[:, ji].sum(1); D[RPAP] = A[:, jp].sum(1); return D          # nan unless every offset finite
def bands():
    checked(); f = f'{OUT}/BANDS_v22.json'; os.path.exists(f) and stop('BANDS_v22.json exists: frozen')
    A, pl = real_rows(); D = rowvals(A); B2 = json.load(open(f'{LB}/difftable/out/BANDS_v2.json')); P2 = B2['_real_E4_profile_-3..+8']
    for o in ([] if DRY else CORE):          # the source check: v2.1's own bands and BANDS_v2's E4 profile reproduce exactly from DEPTH.json
        e = DT.est(D[RN(o)], pl); b = B2[RN(o)]; max(abs(e[0] - b['v']), abs(e[1] - b['lo']), abs(e[2] - b['hi'])) < 1e-9 or stop(f'{RN(o)}: DEPTH.json does not reproduce BANDS_v2')
    for k, o in enumerate([] if DRY else range(-3, 7)): e = DT.est(D[RN(o)], pl); max(abs(e[i] - P2[k][i]) for i in range(3)) < 1e-9 or stop(f'offset {o}: DEPTH.json does not reproduce BANDS_v2 E4 profile')
    B = {}
    for nm in ALLNEW + [RN(o) for o in CORE]:
        e = DT.est(D[nm], pl); B[nm] = dict(v=e[0], lo=e[1], hi=e[2], n_places=e[3], n_letters=int(np.isfinite(D[nm]).sum()))
    B['_meta'] = dict(code=md5f(os.path.abspath(__file__)), difftable=PIN[DTF], depth_json=PIN[f'{LB}/depth/out/DEPTH.json'], form='(199) t form, difftable.est (4000 place draws, seed 59)', source_check='v2.1 bands -1..+2 and BANDS_v2 E4 profile -3..+6 reproduced to < 1e-9', ref='own - NEAR 1, round(E4)')
    json.dump(B, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); print(f'BANDS_v22.json {md5f(f)}')
    for k_, d in B.items():
        if not k_.startswith('_'): print(f'  {k_:60s} {d["v"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]  letters {d["n_letters"]}, places {d["n_places"]}')
# ---------------------------------------------------------------- controls (run once, before any version is scored on v2.2)
# FILED BEFORE THE RUN (ADDENDUM_TABLE22.md): paired plant 'missing -6..-2' on half A must MOVE (-): rows -6..-2, the integrated dose, the papyrus-side sum; must STAY (exactly): +3..+6
PRED = dict(move=[RN(o) for o in PAP] + [RINT, RPAP], stay=[RN(o) for o in (3, 4, 5, 6)])
def grade(D, pl, B, names):
    """'paint' = these per-item values with their places as windows -> {row: (point, word)} against the v2.2 bands (GREEN iff the point lies inside the band)"""
    out = {}
    for nm in names:
        e = DT.est(D[nm], pl); b = B[nm]; out[nm] = (e[0], 'GREEN' if np.isfinite(e[0]) and b['lo'] <= e[0] <= b['hi'] else 'RED')
    return out
def controls():
    checked(); f = f'{OUT}/CONTROLS_v22.json'; os.path.exists(f) and stop('CONTROLS_v22.json exists: the controls run once'); B = json.load(open(f'{OUT}/BANDS_v22.json'))
    A, pl = real_rows(); D0 = rowvals(A); pls = sorted(set(pl.tolist())); halfA = set(pls[::2]); inA = np.array([p in halfA for p in pl])          # v2's halves ((198) 1)
    J2 = json.load(open(f'{LB}/difftable/out/CONTROLS_v2.json')); DRY or sorted(halfA) == J2['halfA'] or stop('half A differs from CONTROLS_v2')
    def zero(A_, offs, mask): A2 = A_.copy(); A2[np.ix_(mask, [OFF13.index(o) for o in offs])] = np.where(np.isfinite(A2[np.ix_(mask, [OFF13.index(o) for o in offs])]), 0., np.nan); return A2
    DM = rowvals(zero(A, PAP, inA)); C = dict(halfA=sorted(halfA), rows={}, code=md5f(os.path.abspath(__file__)), bands=md5f(f'{OUT}/BANDS_v22.json'), pred=PRED); L = []
    for nm in ALLNEW:
        n_ = DT.diff_iv(D0[nm][inA], pl[inA], D0[nm][~inA], pl[~inA]); pa = DT.paired_iv(DM[nm][inA] - D0[nm][inA], pl[inA]); hw = (B[nm]['hi'] - B[nm]['lo']) / 2
        ex0 = bool(np.isfinite(pa[0]) and not (pa[1] <= 0 <= pa[2])); still = bool(np.nanmax(np.abs(DM[nm][inA] - D0[nm][inA])) == 0) if np.isfinite(DM[nm][inA] - D0[nm][inA]).any() else True
        if nm in PRED['move']: w = 'WORKS' if ex0 and pa[0] < 0 else 'BLIND'
        elif nm in PRED['stay']: w = 'still' if still else 'ENTANGLED'
        else: w = 'free'
        np_ = bool(n_['t'][0] <= 0 <= n_['t'][1]); st = ('' if np_ else 'CHECKER ERROR ') + (w if nm in PRED['move'] else ('NO PLANT' if w == 'still' else w))
        C['rows'][nm] = dict(null=n_, null_pass=np_, paired=pa, word=w, status=st, gates=bool(np_ and w == 'WORKS' and nm != RPAP), band_halfwidth=hw)
        L.append(f'{nm:60s} | NULL A-B t {n_["point"]:+.4f} [{n_["t"][0]:+.4f}, {n_["t"][1]:+.4f}]{"" if np_ else " FAIL"} | PAIRED missing -6..-2 {pa[0]:+.4f} [{pa[1]:+.4f}, {pa[2]:+.4f}] {w} | band half-width {hw:.4f} | {st}{" [gates]" if C["rows"][nm]["gates"] else " [does not gate]"}')
    #
    TP = {}
    TP['P0 no change, all letters (plumbing: point = band centre)'] = grade(D0, pl, B, ALLNEW)
    TP['P0h no change, half A only'] = grade({k: v[inA] for k, v in D0.items()}, pl[inA], B, ALLNEW)
    TP['PM paint missing at -6..-2, all letters (THE (216)(b) PLANT)'] = grade(rowvals(zero(A, PAP, np.ones(len(pl), bool))), pl, B, ALLNEW)
    TP['PMh paint missing at -6..-2, half A only'] = grade({k: v[inA] for k, v in rowvals(zero(A, PAP, inA)).items()}, pl[inA], B, ALLNEW)
    TP['PC paint missing at -1..+2 (core), all letters (positive control for the integrated-dose row)'] = grade(rowvals(zero(A, CORE, np.ones(len(pl), bool))), pl, B, [RINT])
    pm = TP['PM paint missing at -6..-2, all letters (THE (216)(b) PLANT)']; need = [RN(o) for o in PAP] + [RINT]; nred = [nm for nm in need if pm[nm][1] == 'RED']
    p0 = all(w == 'GREEN' for _, w in TP['P0 no change, all letters (plumbing: point = band centre)'].values()); p0h = all(w == 'GREEN' for _, w in TP['P0h no change, half A only'].values())
    pmw = 'PASS (every row -6..-2 and the integrated dose turn RED)' if len(nred) == len(need) else ('PARTIAL (RED: ' + ', '.join(nred) + ')' if nred else 'FAIL: BLIND (no graded row turns RED)')
    C['table_plants'] = {k: {nm: list(v) for nm, v in d.items()} for k, d in TP.items()}; C['words'] = dict(P0=p0, P0h=p0h, PM=pmw, PC=TP['PC paint missing at -1..+2 (core), all letters (positive control for the integrated-dose row)'][RINT][1])
    L += ['', 'TABLE-LEVEL PLANTS (paint = real letters, places as windows; graded against BANDS_v22):']
    for k, d in TP.items(): L.append(f'  {k}: ' + '; '.join(f'{nm.split(" [")[0]} {v[0]:+.4f} {v[1]}' for nm, v in d.items()))
    L += [f'  WORDS: no-change all letters {"GREEN" if p0 else "NOT ALL GREEN"}; no-change half A {"GREEN" if p0h else "NOT ALL GREEN"}; PM (paint missing -6..-2): {pmw}; PC (core missing) integrated dose {C["words"]["PC"]}']
    json.dump(C, open(f + '.tmp', 'w'), indent=1, default=float); os.replace(f + '.tmp', f); open(f'{OUT}/CONTROLS_v22.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'CONTROLS_v22.json {md5f(f)}')
# ---------------------------------------------------------------- one version on v2.2 (FE3: beside, report-only)
def score(module, mode, tag, seed, ref, n, nb):
    me = checked(); f = f'{OUT}/TABLE22_{tag}.json'; os.path.exists(f) and stop(f'{f} exists: one reading per TAG'); B = json.load(open(f'{OUT}/BANDS_v22.json')); C = json.load(open(f'{OUT}/CONTROLS_v22.json'))
    RF = f'{LB}/difftable/out/TABLE_{ref}.json'; T0 = json.load(open(RF))
    DT.BA.OFFS = np.arange(-6, 9); DT.OFFS = list(range(-6, 9)); DT.SEED = seed          # widen the depth offsets only; basics.depth reads OFFS at call time
    t0 = time.time(); Dv = DT.version(module, mode, n, nb); rows, info, L21 = DT.table(Dv, json.load(open(f'{LB}/difftable/out/BANDS_v2.json')), tag)
    V = Dv['views']; len(V) == len(T0['views']) or stop('view count differs from the filed table')
    for a, b in zip(V, T0['views']):          # reproduction: every view's E4 depth -3..+8 and every v2.1 row's paint value equal the filed table
        if 'E4' in b: np.allclose(np.asarray(a['E4']['depth'], float)[3:], np.asarray(b['E4']['depth'], float), equal_nan=True, atol=1e-12, rtol=0) or stop('a view\'s -3..+8 depth differs from the filed table')
    def same(x, y):
        x, y = float(x), float(y); return (np.isnan(x) and np.isnan(y)) or abs(x - y) < 1e-12
    len(rows) == len(T0['rows']) or stop('v2.1 row count differs')
    for r, r0 in zip(rows, T0['rows']): (r['row'] == r0['row'] and r['word'] == r0['word'] and same(r['paint'], r0['paint'])) or stop(f'v2.1 row {r["row"]} differs from the filed table: {r["paint"]} {r["word"]} vs {r0["paint"]} {r0["word"]}')
    sp = np.array([o['place'] for o in V]); Ap = np.full((len(V), 13), np.nan)
    for i, o in enumerate(V):
        if o.get('E4') is not None: Ap[i] = np.asarray(o['E4']['depth'], float)[:13]          # OFFS -6..+8 -> the first 13 are -6..+6
    Dp = rowvals(Ap); new = []
    for nm in ALLNEW:
        e = DT.est(Dp[nm], sp); b = B[nm]; g = bool(np.isfinite(e[0]) and b['lo'] <= e[0] <= b['hi']); hw = (b['hi'] - b['lo']) / 2; mat = bool(not g and np.isfinite(e[0]) and (e[0] < b['lo'] - hw or e[0] > b['hi'] + hw))
        new.append(dict(row=nm, paint=e[0], paint_t=[e[1], e[2]], band=[b['v'], b['lo'], b['hi']], word=('GREEN' if g else 'RED') + (' (BESIDE)' if nm == RPAP else ''), material=mat, status=C['rows'][nm]['status'] + (' [gates]' if C['rows'][nm]['gates'] else ' [does not gate]'), n_views=int(np.isfinite(Dp[nm]).sum())))
    L = [f'TABLE v2.2 NEW ROWS ((216)(b)) for {tag}: {Dv["module"]} {Dv["module_md5"]} mode {mode}, seed {seed}; table22.py {me}; BANDS_v22 {md5f(f"{OUT}/BANDS_v22.json")}; CONTROLS_v22 {md5f(f"{OUT}/CONTROLS_v22.json")}; v2.1 rows reproduce TABLE_{ref}.json exactly. REPORT-ONLY (not retroactive).']
    for r in new: L.append(f'{r["word"]:15s}{" MATERIAL" if r["material"] else ""} | {r["row"]:60s} | paint {r["paint"]:+.4f} [t {r["paint_t"][0]:+.4f}, {r["paint_t"][1]:+.4f}] ({r["n_views"]} views) | real {r["band"][0]:+.4f} [{r["band"][1]:+.4f}, {r["band"][2]:+.4f}] | control: {r["status"]}')
    L += ['', 'v2.1 rows (unchanged, reproduced):'] + L21[2:]
    json.dump(dict(code=me, tag=tag, seed=seed, ref=ref, module=Dv['module'], module_md5=Dv['module_md5'], mode=mode, new_rows=new, rows21=rows, paint_E4_profile_m6_p6=[DT.est(Ap[:, j], sp)[0] for j in range(13)]), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    os.replace(f + '.tmp', f); open(f'{OUT}/TABLE22_{tag}.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:len(new) + 1])); print(f'TABLE22_{tag}.json {md5f(f)}; {time.time() - t0:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.1f} GB', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bands', 'controls', 'score', 'smoke']); p.add_argument('module', nargs='?'); p.add_argument('mode', nargs='?'); p.add_argument('tag', nargs='?')
    p.add_argument('--seed', type=int, default=512); p.add_argument('--ref'); p.add_argument('--n', type=int, default=300); p.add_argument('--nb', type=int, default=40); a = p.parse_args()
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15'); os.makedirs(OUT, exist_ok=True); guard_once(); threading.Thread(target=guard_loop, daemon=True).start()
    if a.cmd == 'bands': bands()
    elif a.cmd == 'controls': controls()
    elif a.cmd == 'smoke':          # plumbing only: 2 pairs, 1 batch, widened offsets; prints lengths, never a statistic
        DT.BA.OFFS = np.arange(-6, 9); DT.OFFS = list(range(-6, 9)); DT.SEED = a.seed; Dv = DT.version(a.module, a.mode, 2, 1, True); V = Dv['views']
        print(f'SMOKE: {len(V)} views; E4 depth lengths {[len(o["E4"]["depth"]) for o in V if o.get("E4")]}; frames {[o["frames"] for o in V]}; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.1f} GB')
    else: (a.module and a.mode and a.tag and a.ref) or stop('score needs MODULE MODE TAG --ref'); score(a.module, a.mode, a.tag, a.seed, a.ref, a.n, a.nb)
    os._exit(0)
