"""loop/ft/bound/bound_read2.py = bound_read.py 903738f4 with ONE change, filed before any bound score exists: the check SAME WEIGHTS, SAME SCORES for DVA4 leaves out the letters where the GPU spoilt the first look's run of 21 Dec 22:53, found without any judged reader: START, in the same run, differs there from the known-answer run K_P4A (the judge 22 Dec 04:58:52: START and DVA4 were hit at exactly the same letters). PUB and AR (control run, START clean) stay on all letters.
THE BOUND TEST read (the judge 23:10:12 (1); the test page). Uncalibrated, read ONCE, report-only, no word beyond the three fixed readings of the main number. Prints only differences between readers, never one reader's own score.
  MAIN    r4real minus r4sham, faint letters (the filed 807 P4A even letters), its own 95 %.
  BESIDE  each of the two minus DVA4, 95 % shared over the 6 filed rows of round 4 (first_look.gaps 37f8c617 unchanged); the strength split of those (split2.rows a112caa9 unchanged) and of the main number;
          the same on the 370 clear letters (CLEAR2_P4A.json 6490eb75); and r4real minus PUB next to AR minus PUB (the control's real letters), plus AR minus r4real, on both letter sets.
  CHECKS  the same weights give the same scores as before: DVA4 against the first look's files, PUB and AR against the control's (largest difference at most 1e-4, else nothing is read).
  read GO OUT B511 B512 B513 C511 C512 C513     B = faint scores (score_ft.py), C = clear scores (clear3.py), each holding START, PUB, AR, DVA4, r4real, r4sham
  selftest"""
import sys, os, json; D = 'LABS/first_painters/loop/ft'; sys.path[:0] = [D, D + '/first', D + '/clear']; import first_look as L, split2 as SP, numpy as np; from scipy import stats
F, Q = L.F, L.Q; ME = os.path.abspath(__file__); Q.md5f(L.__file__) == '37f8c6171e62917123937a2a562597ff' or Q.stop('first_look.py'); Q.md5f(SP.__file__) == 'a112caa99559b19eef7b194c7df26113' or Q.stop('split2.py')
R114 = '3b23fa1a'; M6 = 6; TAG = 'BOUND TEST, uncalibrated, report-only'; CL, CLM = D + '/clear/CLEAR2_P4A.json', '6490eb7554eb0d335e998a43f9ac0938'; READERS = ('PUB', 'AR', 'DVA4', 'r4real', 'r4sham')
REF = dict(DVA4=D + '/first/scores/F_P4A_%d.npz', PUB=D + '/scores/C_P4A_%d.npz', AR=D + '/scores/C_P4A_%d.npz'); KNOWN = D + '/scores/K_P4A_%d.npz'; LEAST = 600
WORDS = ('LOWER END ABOVE 0: real patches of faint marks taught this reader more than our ink on the same shapes. This does not say the patches are ink: donors and test letters come from the same teacher.',
         'NOT SHOWN (too few starts). This does not say the setup is the limit.',
         'UPPER END BELOW 0: our ink on the same shapes taught this reader more than real patches of faint marks did.')
def lock(go):
    t = open(go).read() if os.path.exists(go) else ''; any('the checker' in l and 'PASS' in l and Q.md5f(ME) in l for l in t.splitlines()) and '[the judge]' in t and 'BOUND TEST MAY BE READ' in t and R114 in t or Q.stop("GO lacks the judge's BOUND TEST MAY BE READ line, (114), or the checker's PASS naming this file")
def own(R, pl, pairs, m=1):
    """R[reader] = starts x letters (letter - bare). Gap = mean over the starts of a - b in screen units. Half-width = t x sqrt(places^2 + 2 s^2 / starts): places by the painter lab's place bootstrap of this gap;
    s^2 the start noise of ONE reader, from the two-way residual (readers x starts) over the readers in R, df (k-1)(starts-1); t at 1 - .05 / (2 m). Places.f is linear, so one reader's screen value is used for the residual"""
    Z = Q.Places(pl); n = len(F.BBS); y = np.array([[Z.f(v) for v in R[r]] for r in R]); k = len(R); res = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + y.mean(); df = (k - 1) * (n - 1); s2 = float((res ** 2).sum() / df); t = float(stats.t.ppf(1 - .05 / (2 * m), df)); o = {}
    for a, b in pairs: d = R[a] - R[b]; e = [Z.f(x) for x in d]; o[f'{a} minus {b}'] = dict(gap=float(np.mean(e)), hw=t * float(np.sqrt(Z.sd(d.mean(0)) ** 2 + 2 * s2 / n)), each=[float(x) for x in e], df=df, readers=list(R))
    return o
def word(v): return WORDS[0] if v['gap'] - v['hw'] > 0 else WORDS[2] if v['gap'] + v['hw'] < 0 else WORDS[1]
def line(name, v, mark=True): return f"{name} {v['gap']:+.4f} [{v['gap'] - v['hw']:+.4f}, {v['gap'] + v['hw']:+.4f}], starts {' / '.join(f'{x:+.4f}' for x in v['each'])}" + (', NOT SHOWN (too few starts)' if mark and abs(v['gap']) <= v['hw'] else '')
def load(fs, half, ref=None):
    X = [F.load(f, half) for f in fs]; [x[2] for x in X] == list(F.BBS) or Q.stop('the three starts'); pl = X[0][1]; all((x[1] == pl).all() for x in X) or Q.stop('other letters')
    return {r: np.stack([x[0][f'{r}_p{s}_b{s}'] for x, s in zip(X, F.BBS)]) for r in READERS}, pl
def clean(z, k):
    """letters of a run where START is as in the known-answer run"""
    (z['place'] == k['place']).all() or Q.stop('other letters'); a, b = ([str(x) for x in q['names']].index('START') for q in (z, k)); str(z['weight'][a]) == str(k['weight'][b]) or Q.stop('START has other weights'); return np.maximum(np.abs(z['letter'][a] - k['letter'][b]), np.abs(z['bare'][a] - k['bare'][b])) <= 1e-6
def same(R, pl, ref, known):
    """the same weights on the same letters give the same scores as in the look and the control"""
    o, worst, left = [], 0., []
    for r, p in ref.items():
        for i, s in enumerate(F.BBS):
            z = np.load(p % s, allow_pickle=False); (z['place'] == pl).all() or Q.stop(f'{p % s}: other letters'); j = [str(x) for x in z['names']].index(f'{r}_p{s}_b{s}'); k = clean(z, np.load(known % s, allow_pickle=False)); left.append(int((~k).sum())) if r == 'DVA4' else None; k.sum() >= LEAST and (r == 'DVA4' or k.all()) or Q.stop(f'{r} {s}: only {int(k.sum())} clean letters'); worst = max(worst, float(np.abs((z['letter'][j] - z['bare'][j]) - R[r][i])[k].max()))
    o.append(f'SAME WEIGHTS, SAME SCORES: DVA4 against the first look, PUB and AR against the control, 3 starts: largest difference {worst:.1e} (bar 1e-4); DVA4 without the {" / ".join(map(str, left))} letters that the GPU spoilt in the old run -> ' + ('PASS' if worst <= 1e-4 else 'FAIL')); return o, worst <= 1e-4
def block(R, pl, what, t=None):
    """the numbers for one letter set; t = teacher medians for the strength split (faint letters only)"""
    J = dict(main=own({r: R[r] for r in ('r4real', 'r4sham', 'DVA4')}, pl, [('r4real', 'r4sham')])['r4real minus r4sham'], each=L.gaps({c: R[c] - R['DVA4'] for c in ('r4real', 'r4sham')}, pl, M6),
             setup=own({r: R[r] for r in ('r4real', 'PUB', 'AR')}, pl, [('r4real', 'PUB'), ('AR', 'PUB'), ('AR', 'r4real')]))
    o = [f'{what}: ' + line('MAIN, r4real minus r4sham, own 95 %:', J['main'])] + [f'{what}, BESIDE: ' + line(f'{c} minus DVA4 (95 % shared over the {M6} filed rows):', v) for c, v in J['each'].items()]
    o += [f'{what}, BESIDE, the setup (each its own 95 %, not shared): ' + '; '.join(line(k, v) for k, v in J['setup'].items())]
    if t is not None:
        J['split'] = SP.rows({c: R[c] - R['DVA4'] for c in ('r4real', 'r4sham')}, pl, t, M6); J['split_main'] = {f'{a}-{b}': own({r: R[r][:, k] for r in ('r4real', 'r4sham', 'DVA4')}, pl[k], [('r4real', 'r4sham')])['r4real minus r4sham'] for (a, b), k in zip(SP.BINS, SP.masks(t))}
        o += [f'{what}, STRENGTH SPLIT, teacher {b} ({j["letters"]} letters): ' + line('MAIN r4real minus r4sham (own 95 %)', J['split_main'][b]) + '; ' + '; '.join(line(f'{c} minus DVA4', v) for c, v in j['rows'].items()) for b, j in J['split'].items()]
    return o, J
def read(go, out, *fs, ref=REF, known=KNOWN):
    lock(go); os.path.exists(out + '.json') and Q.stop('read once already'); len(fs) == 6 or Q.stop('three faint score files, then three clear'); Q.md5f(CL) == CLM or Q.stop('clear list')
    B, pb = load(fs[:3], 'P4A'); C, pc = load(fs[3:], 'P4A'); z = np.load(SP.LST, allow_pickle=False); Q.md5f(SP.LST) == SP.LMD and (z['place'] == pb).all() or Q.stop('faint letters are not the filed 807'); (np.array([q['place'] for q in json.load(open(CL))['letters']]) == pc).all() or Q.stop('clear letters are not the filed list')
    o, ok = same(B, pb, ref, known)
    if not ok: print('\n'.join(o + ['NOTHING READ: the scores of known weights moved.'])); sys.exit(2)
    a, JA = block(B, pb, 'FAINT LETTERS (807, P4A even)', z['t']); b, JB = block(C, pc, f'CLEAR LETTERS ({len(pc)}, teacher median >= 208)')
    T = [f'{TAG}. Paris 4, raw screen units; differences between readers only. No promotion, drop or adoption.'] + o + a + [f'THE READING (fixed before any score, faint letters only): {word(JA["main"])}'] + b + ['Clear letters, the split and the setup lines stand beside, with no word.']
    print('\n'.join(T)); open(out + '.log', 'w').write('\n'.join(T) + '\n'); json.dump(dict(tag=TAG, faint=JA, clear=JB, reading=word(JA['main']), code=Q.md5f(ME), files=[Q.md5f(f) for f in fs]), open(out + '.json', 'x'), indent=1, default=float)
def locktest(good):
    import io, contextlib; f = 'TMP' % os.getpid(); r = []
    for i in range(-1, len(good)):
        open(f, 'w').write('\n'.join(l for j, l in enumerate(good) if j != i)); b = io.StringIO()
        try:
            with contextlib.redirect_stdout(b), contextlib.redirect_stderr(b): lock(f)
            said = 'yes'
        except SystemExit as e: said = b.getvalue() + str(e)
        r.append(said == 'yes' if i < 0 else 'GO lacks' in said)
    return all(r)
def selftest():
    import tempfile; r = np.random.default_rng(7); z = np.load(SP.LST, allow_pickle=False); pb, t = z['place'], z['t']; pc = np.array([q['place'] for q in json.load(open(CL))['letters']]); ok = []
    def world(pl, gain, sn=.004):
        b = r.normal(0, .05, len(pl)); return {x: np.stack([b + (gain if x == 'r4real' else 0) + r.normal(0, sn) + r.normal(0, .03, len(pl)) for _ in F.BBS]) for x in READERS}
    fp = sum(abs(own({x: w[x] for x in ('r4real', 'r4sham', 'DVA4')}, pb, [('r4real', 'r4sham')])['r4real minus r4sham']['gap']) > own({x: w[x] for x in ('r4real', 'r4sham', 'DVA4')}, pb, [('r4real', 'r4sham')])['r4real minus r4sham']['hw'] for w in [world(pb, 0.) for _ in range(300)]); ok.append(fp <= 27); print('equal rows: the main interval misses 0 in', fp, 'of 300 (aim 15)')
    hit = sum(word(own({x: w[x] for x in ('r4real', 'r4sham', 'DVA4')}, pb, [('r4real', 'r4sham')])['r4real minus r4sham']) == WORDS[0] for w in [world(pb, .03) for _ in range(100)]); ok.append(hit >= 70); print('a true +.03: lower end above 0 in', hit, 'of 100')
    ok.append(word(dict(gap=-.05, hw=.01)) == WORDS[2] and word(dict(gap=.0, hw=.01)) == WORDS[1]); ok.append(locktest(['[the judge] BOUND TEST MAY BE READ', f'(114) {R114}', f'[the checker] PASS {Q.md5f(ME)}']))
    d = tempfile.mkdtemp(dir='TMP'); B, C = world(pb, .03), world(pc, .02); fs = []
    for nm, W, pl in (('B', B, pb), ('C', C, pc)):
        for i, s in enumerate(F.BBS): tg = ['START'] + [f'{x}_p{s}_b{s}' for x in READERS]; np.savez(f'{d}/{nm}_{s}.npz', letter=np.stack([np.zeros(len(pl))] + [W[x][i] for x in READERS]), bare=np.zeros((6, len(pl))), names=np.array(tg), place=pl, weight=np.array(['x'] * 6), start=s, half='P4A', code='made-up', device='none'); fs.append(f'{d}/{nm}_{s}.npz')
    ref = dict(DVA4=d + '/B_%d.npz', PUB=d + '/B_%d.npz', AR=d + '/B_%d.npz'); g = d + '/GO.txt'; open(g, 'w').write(f'[the judge] BOUND TEST MAY BE READ (114) {R114}\n[the checker] PASS {Q.md5f(ME)}\n')
    import io, contextlib; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): read(g, d + '/OUT', *fs, ref=ref, known=d + '/B_%d.npz')
    T = buf.getvalue(); print(T.split('\n')[2][:200]); ok.append('SAME WEIGHTS' in T and 'PASS' in T.split('\n')[1] and T.count('STRENGTH SPLIT') == 3 and WORDS[0][:20] in T and os.path.exists(d + '/OUT.json'))
    try:
        with contextlib.redirect_stdout(io.StringIO()): read(g, d + '/OUT', *fs, ref=ref, known=d + '/B_%d.npz')
        ok.append(False)
    except SystemExit: ok.append(True)
    def old(tags, n):      # an old run where n letters of the given readers were spoilt
        for s in F.BBS: q = dict(np.load(f'{d}/B_{s}.npz', allow_pickle=False)); q['letter'] = q['letter'].copy(); nm = [str(x) for x in q['names']]; [q['letter'].__setitem__((nm.index(t if t == 'START' else f'{t}_p{s}_b{s}'), slice(0, n)), 9.) for t in tags]; np.savez(f'{d}/O_{s}.npz', **q)
        rf = dict(ref, DVA4=d + '/O_%d.npz')
        try:
            with contextlib.redirect_stdout(io.StringIO()): return same(B, pb, rf, d + '/B_%d.npz')[1]
        except SystemExit: return 'stop'
    ok += [old(('START', 'DVA4'), 82) is True, old(('DVA4',), 5) is False, old(('START', 'DVA4'), 300) == 'stop']
    z0 = [int((~clean(np.load(REF['DVA4'] % s, allow_pickle=False), np.load(KNOWN % s, allow_pickle=False))).sum()) for s in F.BBS]; z1 = [int((~clean(np.load(REF['PUB'] % s, allow_pickle=False), np.load(KNOWN % s, allow_pickle=False))).sum()) for s in F.BBS]; print('real files, START only: letters spoilt in the first look', z0, 'in the control', z1); ok.append(z1 == [0, 0, 0] and max(z0) <= 807 - LEAST)
    print('BOUND SELFTEST', 'PASS' if all(ok) else 'FAIL', [bool(x) for x in ok]); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else read(*sys.argv[2:])
