"""lab plateau (the test rules the test rules f0654c6d, step (a); PF0_PLATEAU.md): the papyrus-side plateau of real ink's own - NEAR 1 profile, summed over -6..-2,
aligned on round(E4), place means, 99 % place bootstrap; placebo NEAR 2 - NEAR 1 beside. Reader-free, report-only, CPU, TR2 (i), no volume read.
REUSES lab depth's analyze.py (cba789a1) UNCHANGED via runpy: its Pool (4000 place draws, seed 59, sqrt(n) x count weights), aligned(), EST, OFF, q99.
NEAR 2 - NEAR 1 per letter = 2 x (prof - prof_mn), exactly (prof = lm(own) - lm(N1); prof_mn = lm(own) - (lm(N1) + lm(N2)) / 2), on the letters with 2 NEARs.

       plateau.py run            the ONE reading (needs CHECKED_EXT2_PLATEAU.txt naming this code; refuses if out/PLATEAU.json exists)
       plateau.py dry FAKE.json  the full path on made-up data -> dry/
CPU, nice >= 15, 3 threads; a 10 s guard stops the process (no output) if free + inactive < 16 GB, swap > start + .5 GB, or RSS > 5 GB."""
import os, sys
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '3'
import json, io, time, runpy, hashlib, threading, subprocess, resource, contextlib
import numpy as np
HERE = 'LABS/plateau'; DEP = 'LABS/depth'; CHECKED = f'{HERE}/CHECKED_EXT2_PLATEAU.txt'
PIN = {'analyze.py': 'cba789a16634099d5fd53c6a45a14721', 'DEPTH.json': '9d1731fe98777b3928249e9ae90ab115', 'TABLES.json': '425137ebdf6660c051baf734fb1397ab'}
FILED_E4 = [.022, .029, .033, .028, .026, .042, .067, .081, .067, .033, .007, -.004, -.011]      # (216) section 1, place means at -6..+6, 3 decimals
SWAP0_MB = float(os.environ.get('PLATEAU_SWAP0_MB', '9087'))                                       #
WIN = {'pap -6..-2': (-6, -2), 'core -1..+2': (-1, 2), 'deep +3..+4': (3, 4), 'total -6..+4': (-6, 4)}; DEC = 'pap -6..-2'; PLANT_ADD = .03
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x, code=1): print('REFUSED / STOP: ' + x, flush=True); os._exit(code)
def mem():
    o = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout; d = {}
    for l in o.splitlines():
        if ':' in l:
            k, v = l.split(':', 1); v = v.strip().rstrip('.')
            if v.isdigit(): d[k.strip()] = int(v)
    fr = (d.get('Pages free', 0) + d.get('Pages inactive', 0)) * 16384 / 2 ** 30; s = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
    sw = float(s.split('used = ')[1].split('M')[0]); return fr, sw
def guard_once():
    fr, sw = mem(); rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    if fr < 16: stop(f'YIELD: free + inactive {fr:.1f} GB < 16; no output written', 3)
    if sw > SWAP0_MB + 512: stop(f'YIELD: swap {sw:.0f} MB > start {SWAP0_MB:.0f} + 512; no output written', 3)
    if rss > 5: stop(f'RSS {rss:.1f} GB > 5; no output written', 3)
def guard_loop():
    while True: guard_once(); time.sleep(10)
def load(F, outdir):
    """run lab depth's analyze.py unchanged on F (a symlink or the fake) with its TABLES written beside F; return its namespace"""
    md5f(f'{DEP}/analyze.py') == PIN['analyze.py'] or stop('analyze.py is not cba789a1')
    sys.argv = [f'{DEP}/analyze.py', F]
    with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path(f'{DEP}/analyze.py')
    return G
OUT = []
def pr(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.append(s)
def main(mode, F):
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15')
    guard_once(); threading.Thread(target=guard_loop, daemon=True).start(); t0 = time.time()
    real = mode in ('pre', 'run'); odir = f'{HERE}/out' if real else os.path.dirname(F); me = md5f(os.path.abspath(__file__))
    if real:
        md5f(F) == PIN['DEPTH.json'] or stop('DEPTH.json is not 9d1731fe')
        if mode == 'run':
            os.path.exists(f'{odir}/PLATEAU.json') and stop('out/PLATEAU.json exists: one reading')
            os.path.exists(CHECKED) and me in open(CHECKED).read() or stop('CHECKED_EXT2_PLATEAU.txt does not name this code')
    G = load(F, os.path.dirname(F)); PO, aligned, EST, OFF, q99, R, PROF, PROFM = (G[k] for k in ('PO', 'aligned', 'EST', 'OFF', 'q99', 'R', 'PROF', 'PROFM'))
    TJ = json.load(open(f'{os.path.dirname(F)}/TABLES.json'))
    pr(f'lab plateau plateau.py {me} mode {mode}: {F} (md5 {md5f(F)}); analyze.py {PIN["analyze.py"]}; {len(R)} letters, {len(PO.pl)} places, 2-NEAR letters {int(np.isfinite(PROFM).all(1).sum())}')
    # ---------------------------------------------------------------- reproduction (gates every interval)
    v4, _ = PO(aligned(EST['E4'])); filed = np.array(TJ['partA']['E4']['prof'], float)
    if real:
        rj = md5f(f'{os.path.dirname(F)}/TABLES.json'); d_f = float(np.nanmax(np.abs(v4 - filed))); d_r = float(np.max(np.abs(v4 - np.array(FILED_E4))))
        pr(f'REPRODUCTION: re-run TABLES.json md5 {rj} (filed {PIN["TABLES.json"]}: {"IDENTICAL" if rj == PIN["TABLES.json"] else "DIFFERENT"}); E4 profile vs filed TABLES.json max |d| {d_f:.2e}; vs (216)\'s 3-decimal values max |d| {d_r:.4f}')
        pr('  o:      ' + ' '.join(f'{o:+6d}' for o in OFF)); pr('  ours:   ' + ' '.join(f'{x:+.3f}' for x in v4)); pr('  (216):  ' + ' '.join(f'{x:+.3f}' for x in FILED_E4))
        ok = rj == PIN['TABLES.json'] and d_f < 1e-9 and d_r <= .0015; pr(f'  -> REPRODUCTION {"PASSES" if ok else "FAILS"}')
        ok or stop('reproduction failed: no interval counts')
    # ---------------------------------------------------------------- inputs exercise the test
    has2 = np.isfinite(PROFM).all(1); PL = np.where(has2[:, None], 2 * (PROF - PROFM), np.nan)
    for e in ('E4', 'E3', 'E2'):
        A = aligned(EST[e]); nf = np.isfinite(A).sum(0); sd = np.nanstd(A, 0); npl = [len(set(np.asarray([o['place'] for o in R])[np.isfinite(A[:, j])])) for j in range(len(OFF))]
        pr(f'INPUTS {e}: per offset -6..+6, letters with a value: {nf.tolist()}; places: {npl}; letter sd: ' + ' '.join(f'{x:.3f}' for x in sd))
    if mode == 'pre':
        cols = [int(np.flatnonzero(OFF == o)[0]) for o in range(-6, -1)]; A = aligned(EST['E4']); Ap = A.copy(); Ap[:, cols] += PLANT_ADD; vp, _ = PO(Ap)
        pr(f'PLANT 1 mechanics (point only): sum -6..-2 own {v4[cols].sum():+.4f} (= the filed table\'s values summed), planted {vp[cols].sum():+.4f}, rise {vp[cols].sum() - v4[cols].sum():+.4f} (target +.150)')
        open(f'{HERE}/logs/pre_out.txt', 'w').write('\n'.join(OUT) + '\n'); pr(f'pre done {time.time() - t0:.0f} s'); return
    # ---------------------------------------------------------------- the reading
    def sums(v, B):
        r = {}
        for nm, (a, b) in WIN.items():
            j = [int(np.flatnonzero(OFF == o)[0]) for o in range(a, b + 1)]; Bs = B[:, j].sum(1); r[nm] = (float(v[j].sum()), q99(Bs), int(np.isnan(Bs).sum())); r['_' + nm] = Bs
        r['frac core/total'] = (r['core -1..+2'][0] / r['total -6..+4'][0], q99(r['_core -1..+2'] / r['_total -6..+4']), 0); return r
    def show(tag, v, B, S):
        pr(f'  {tag}'); pr('     o: ' + ' '.join(f'{o:+6d}' for o in OFF)); pr('     v: ' + ' '.join(f'{x:+.3f}' for x in v))
        pr('    lo: ' + ' '.join(f'{q99(B[:, j])[0]:+.3f}' for j in range(len(OFF)))); pr('    hi: ' + ' '.join(f'{q99(B[:, j])[1]:+.3f}' for j in range(len(OFF))))
        for nm in list(WIN) + ['frac core/total']: pr(f'    sum {nm:15s} {S[nm][0]:+.4f} [{S[nm][1][0]:+.4f}, {S[nm][1][1]:+.4f}]' + (f'  (draws with a nan offset: {S[nm][2]})' if S[nm][2] else ''))
    RES = {}
    for e in ('E4', 'E3', 'E2'):
        pr(f'\n== frame round({e})' + ('  (THE DECIDER FRAME)' if e == 'E4' else '  (frame robustness, beside, no word)'))
        A = aligned(EST[e]); v, B = PO(A); So = sums(v, B); show('own - NEAR 1 (all letters)', v, B, So)
        Ap = aligned(EST[e], PL); vp, Bp = PO(Ap); Sp = sums(vp, Bp); show('PLACEBO NEAR 2 - NEAR 1 (2-NEAR letters), same alignment', vp, Bp, Sp)
        v2, B2 = PO(A, has2); S2 = sums(v2, B2); pr(f'  beside: own - NEAR 1 on the 2-NEAR letters only: sum {DEC} {S2[DEC][0]:+.4f} [{S2[DEC][1][0]:+.4f}, {S2[DEC][1][1]:+.4f}]')
        RES[e] = dict(own=dict(prof=v, lo=[q99(B[:, j])[0] for j in range(len(OFF))], hi=[q99(B[:, j])[1] for j in range(len(OFF))], sums={k: x for k, x in So.items() if not k.startswith('_')}),
                      placebo=dict(prof=vp, lo=[q99(Bp[:, j])[0] for j in range(len(OFF))], hi=[q99(Bp[:, j])[1] for j in range(len(OFF))], sums={k: x for k, x in Sp.items() if not k.startswith('_')}),
                      own_2near_pap=S2[DEC][:2])
        if e == 'E4': SO4, SP4, A4, v4b = So, Sp, A, v
    # ---------------------------------------------------------------- plants (E4 frame, real side)
    cols = [int(np.flatnonzero(OFF == o)[0]) for o in range(-6, -1)]; Ap1 = A4.copy(); Ap1[:, cols] += PLANT_ADD; vq, Bq = PO(Ap1); Sq = sums(vq, Bq); rise = Sq[DEC][0] - SO4[DEC][0]
    p1 = abs(rise - 5 * PLANT_ADD) <= .002; pr(f'\n== PLANTS (E4 frame)\n  P1 +{PLANT_ADD} log at -6..-2 on every letter\'s own profile: sum {Sq[DEC][0]:+.4f} [{Sq[DEC][1][0]:+.4f}, {Sq[DEC][1][1]:+.4f}]; rise {rise:+.4f} (target +.150 +- .002) -> {"PASS" if p1 else "FAIL"}')
    p2 = SP4[DEC][1][0] <= 0 <= SP4[DEC][1][1]; pr(f'  P2 own replaced by NEAR 2 (= the placebo computation): sum {SP4[DEC][0]:+.4f} [{SP4[DEC][1][0]:+.4f}, {SP4[DEC][1][1]:+.4f}] -> {"reads ~0 (interval includes 0)" if p2 else "does NOT read 0"}')
    lo_pos = SO4[DEC][1][0] > 0; pl0 = p2
    word = ('PLATEAU SHOWN' if (lo_pos and pl0) else 'PLATEAU NOT SHOWN') if p1 else 'PLATEAU NOT SHOWN, UNPROVEN (plant P1 failed)'
    pr(f'\n  THE WORD: {word} | sum -6..-2 {SO4[DEC][0]:+.4f} [{SO4[DEC][1][0]:+.4f}, {SO4[DEC][1][1]:+.4f}] lower end > 0: {lo_pos}; placebo {SP4[DEC][0]:+.4f} [{SP4[DEC][1][0]:+.4f}, {SP4[DEC][1][1]:+.4f}] includes 0: {pl0}; P1 {p1}')
    RES['plants'] = dict(P1=dict(sum=Sq[DEC][:2], rise=rise, passes=p1), P2=dict(sum=SP4[DEC][:2], includes0=p2)); RES['word'] = word; RES['code'] = me; RES['input'] = md5f(F)
    tag = 'PLATEAU' if real else 'PLATEAU_DRY'
    open(f'{odir}/{tag}.txt', 'w').write('\n'.join(OUT) + '\n'); json.dump(RES, open(f'{odir}/{tag}.json.tmp', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (bool(x) if isinstance(x, np.bool_) else str(x)))
    os.replace(f'{odir}/{tag}.json.tmp', f'{odir}/{tag}.json'); pr(f'{tag}.json {md5f(f"{odir}/{tag}.json")} written; {time.time() - t0:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')
if __name__ == '__main__':
    m = sys.argv[1]; m in ('pre', 'run', 'dry') or stop('mode pre|run|dry')
    main(m, f'{HERE}/work/DEPTH.json' if m != 'dry' else os.path.abspath(sys.argv[2]))
    os._exit(0)
