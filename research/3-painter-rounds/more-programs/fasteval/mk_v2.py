p='LABS/fasteval/code/probe.py'; s=open(p).read()
def sub(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a[:80]); s=s.replace(a,b)
sub(" ZT = 2.5758 / 1.96          # five ties at 99 % each = 95 % for all five together\n","\n")
# --- streams
sub("    'T1R0': ('P4A', {'T1R0'","    'T4R0': ('P4A', {'T1R0': (R0[:12] + pr(16, 2), LOG('r2-t1r0', 'R2T1R0')), 'T2R0': (R0[:14] + pr(16, 4), LOG('r2-t2r0', 'R2T2R0')), 'T4R0': (list(range(32)), LOG('r2-t4r0', 'R2T4R0'))}),\n    'A40': ('P4A', {'A40': (R0, LOG('r2-a40', 'R2A40'))}), **{x: ('P4A', {x: (list(range(22)), LOG('r2-' + x.lower(), 'R2' + x))}) for x in ('T2R10', 'T2R40', 'T2Rall')},\n    'T1R0': ('P4A', {'T1R0'")
sub("'PUBR': ('P4B', {'PUBR': (R0, None)})}","'PUBR': ('P4B', {'PUBR': (R0, None)}), 'PUBQ': ('P4B', {'PUBQ': (R0, None)}),\n    'TUNED_B': ('P4B', {'PUBFC': (R0[:12] + pr(16, 2), None), 'C2': (R0[:14] + pr(16, 4), LOG('p4-c2', 'C2')), 'CMOST': ([0, 1, 8, 9, 10, 11] + pr(16, 5), LOG('p4-cmost', 'CMOST'))})}")
sub("    return R2.build(*g, {'FU5': 'U4R0', 'PUBR': 'AR'}.get(stream, stream))[0]","""    if stream == 'PUBQ':                                                                                       # train3p4 f77560fd's own rule: every 4th source window
        D, TU, W, src, _ = R2.T3.world(a, px, a2, '0B', seed, sp, False); p0 = R2.T3.pool('RP', a2, px, D, TU, W, '0B', seed, src, None); DP, TUP, WP, srcP = R2.mbuild.world(R2.A, a2, R2.P4.S, a.kit, a.items, px, seed, side)
        return R2.mbuild.union_full(a2, px, p0, DP, TUP, WP, sorted(srcP)[::4], seed, R2.M.ts('0B', seed))[0]
    return R2.build(*g, {'FU5': 'U4R0', 'PUBR': 'AR', 'TUNED_B': 'T4R0'}.get(stream, stream))[0]""")
# --- odd letters inside even windows
sub("all(even(e['place']) for e in K) or stop('an odd place'); return P, K, dict(","all(even(e['place']) for e in K) or stop('an odd place'); ws = {e['w'] for e in K}; inside = sum(e['w'] in ws for e in L if not even(e['place'])); inside and stop(f'{inside} odd letters lie in windows of even letters')\n    return P, K, dict(odd_letters_in_these_windows=inside, ")
# --- pins on writing
sub("def imp(name):","""def pin(f): open(f'{BIG}/PINS.txt', 'a').write(f'{md5f(f)}  {os.path.basename(f)}\\n')          # md5 written the moment a file is; score() checks every file it reads
def pinned(f, c={}):
    c or c.update({l.split()[1]: l.split()[0] for l in open(f'{BIG}/PINS.txt')}); c.get(os.path.basename(f)) == md5f(f) or stop(f'{os.path.basename(f)} is not as pinned'); return f
def imp(name):""")
sub("os.replace(f + '.tmp.npz', f); print(half","os.replace(f + '.tmp.npz', f); pin(f); print(half")
sub("    for x in todo: np.savez(f'{BIG}/M_{x}_{seed}.npz', A=A[x], B=B[x], n=n, match=same[x], code=md5f(os.path.abspath(__file__)))","    for x in todo: np.savez(f'{BIG}/M_{x}_{seed}.npz', A=A[x], B=B[x], n=n, match=same[x], logged=logs[x] is not None, code=md5f(os.path.abspath(__file__))); pin(f'{BIG}/M_{x}_{seed}.npz')")
# --- orders
i=s.index("SHOWN = [("); j=s.index("REPS = [(")
s=s[:i]+'''# (arm a, arm b, the full test's printed gap a - b, its interval, tier). Tier 1 = must have the right sign; tier 2 = seed-sensitive, must only not be contradicted
SHOWN = [('AR', 'PUB', .1430, .1169, .1691, 1), ('T2Rall', 'PUB', .1260, .0968, .1551, 1), ('T2Rall', 'T2R0', .1009, .0701, .1318, 1), ('AR', 'DVA4', .1002, .0750, .1253, 1), ('AR', 'DVA8', .1237, .0984, .1491, 1), ('U4R0', 'PUB', .0463, .0182, .0744, 1), ('DVA4', 'PUB', .0429, .0185, .0672, 1),
         ('T2R40', 'PUB', .0354, .0076, .0632, 1), ('T1R0', 'PUB', .0291, .0041, .0541, 1), ('T2R10', 'PUB', .0282, .0002, .0563, 1), ('DVA4', 'DVA1', .0446, .0176, .0716, 1), ('DVA4', 'A40', .0241, .0002, .0481, 1), ('U4R0', 'DVA8', .0270, .0030, .0510, 1), ('T1R0', 'DVA1', .0308, .0077, .0539, 1),
         ('T1R0', 'U1R0', .0546, .0268, .0823, 1), ('Tp1R0', 'U1R0', .0357, .0081, .0633, 1), ('C6T', 'U1R0', .0475, .0224, .0726, 1), ('C6', 'U1R0', .0278, .0028, .0527, 1), ('DVA1', 'U1R0', .0238, .0009, .0467, 1),
         ('PUBR', 'PUB', .1445, .1280, .1613, 1), ('PUBQ', 'PUB', .1198, .1006, .1398, 1), ('PUBFC', 'PUB', .0378, .0228, .0532, 1), ('C2', 'PUB', .0429, .0248, .0607, 1), ('CMOST', 'PUB', .0349, .0168, .0537, 1), ('FU5', 'PUB', .0356, .0158, .0554, 1), ('BSL4', 'PUB', .0374, .0175, .0574, 1), ('DVB4', 'PUB', .0317, .0120, .0514, 1), ('PUBR', 'PUBQ', .0247, .0138, .0354, 1),
         ('DVA4', 'DVA8', .0236, .0017, .0454, 2), ('PUBFM0', 'PUB', .0224, .0010, .0425, 2)]
TIES = [('DVA4', 'U4R0', -.0035, -.0281, .0212), ('C6', 'T1R0', -.0268, -.0554, .0018), ('C6T', 'T1R0', -.0071, -.0354, .0212), ('DVB4', 'FU5', -.0039, -.0193, .0114), ('BSL4', 'FU5', .0018, -.0136, .0172), ('PUBFC', 'PUBFM0', .0154, -.0040, .0338), ('C2', 'PUBFC', .0051, -.0099, .0215)]
REALINK = ('AR', 'PUBR', 'PUBQ', 'A40', 'T2R10', 'T2R40', 'T2Rall')          # arms that saw real Paris4 ink; the painted arms are the rest
'''+s[j:]
sub("x = [a for a in S[h] if a not in ('PUB', 'AR', 'PUBR') and '@' not in a]","x = [a for a in S[h] if a != 'PUB' and a not in REALINK and '@' not in a]")
i=s.index("    for a, b, why in SHOWN:"); j=s.index("    pp = [p for p in pts if p[0] not in")
s=s[:i]+'''    loo = lambda *x: slope([p for p in pts if p[0] not in x])
    for a, b, v, lo, hi, t in SHOWN:
        h = HALF[a]; g = gap(a, b, h); c = g['value'] > 0 if t == 1 else g['value'] + g['hw'] >= 0; ok2.append(c); o.append(f'SHOWN {a} > {b} (full test {v:+.4f} [{lo:+.4f}, {hi:+.4f}]' + (', seed-sensitive' if t == 2 else '') + f'): screen {g["value"] * k:+.4f} +- {g["hw"] * abs(k):.4f}; full test, even places {full[h][a] - full[h][b]:+.4f} -> ' + (('sign right' if c else 'SIGN WRONG') if t == 1 else 'not contradicted' if c else 'CONTRADICTED'))
    for a, b, v, lo, hi in TIES:
        h = HALF[a]; g = gap(a, b, h); q = loo(a, b); l, u = sorted((q * (g['value'] - g['hw']), q * (g['value'] + g['hw']))); c = not (l > hi or u < lo); ok3.append(c); o.append(f'TIE {a} - {b} (full test {v:+.4f} [{lo:+.4f}, {hi:+.4f}]): screen {q * g["value"]:+.4f} [{l:+.4f}, {u:+.4f}] -> ' + ('inside or overlapping' if c else 'WHOLLY OUTSIDE'))
    P2, P3 = all(ok2), all(ok3); o.append(f'P2 SHOWN ORDERS: {sum(ok2)} of {len(ok2)} hold -> ' + ('PASS' if P2 else 'FAIL')); o.append(f'P3 TIES: {sum(ok3)} of {len(ok3)} hold -> ' + ('PASS' if P3 else 'FAIL'))
'''+s[j:]
sub("pp = [p for p in pts if p[0] not in ('AR', 'PUBR')]","pp = [p for p in pts if p[0] not in REALINK]")
# --- self-test world: every arm's true gap = the full test's
i=s.index("tr = {'PUB': 0,"); j=s.index("    def world(noise, flip=False):")
s=s[:i]+"tr = dict(PUB=0, AR=.143, T2Rall=.126, T2R40=.0354, T2R10=.0282, T2R0=.025, T4R0=.0204, A40=.0187, DVA1=-.0017, DVA4=.0429, DVA8=.0193, U1R0=-.0254, U4R0=.0463, T1R0=.0291, Tp1R0=.0102, C6=.0023, C6T=.0221, PUBR=.1445, PUBQ=.1198, PUBFM0=.0224, PUBFC=.0378, C2=.0429, CMOST=.0349, FU5=.0356, BSL4=.0374, DVB4=.0317)\n"+s[j:]
# --- score: names, seeds, batch match, pins
sub("real = {'PUB': 'MB', 'AR': 'R2AR', 'U1R0': 'R2U1R0', 'U4R0': 'R2U4R0', 'T1R0': 'R2T1R0', 'Tp1R0': 'R2Tp1R0'}","real = {'PUB': 'MB'} | {a: 'R2' + a for a in HALF if any(q.split('__')[1] == 'R2' + a for q in nm)}")
sub("if q.split('__')[1] == x])","if q.split('__')[1] == x and q.split('__')[3] in ('s511', 's512', 's513')])")
sub("arms = ['PUB'] + [a for a in HALF if HALF[a] == half and a != 'PUB'];","arms = ['PUB'] + [a for a in HALF if HALF[a] == half and a != 'PUB']; miss = [a for a in arms if not len(cell(real.get(a, a)))]; miss and stop(f'no full-test scores for {miss}');")
sub("M = {n: np.load(f'{BIG}/M_{a}_{s}.npz') for n, a, s in src};","M = {n: np.load(pinned(f'{BIG}/M_{a}_{s}.npz')) for n, a, s in src}; bad = [(n, q['match'].tolist()) for n, q in M.items() if int(q['n']) != N or bool(q['logged']) and (q['match'][2] or q['match'][:2].sum() != N)]; bad and stop(f'batches are not the ones the reader trained on: {bad}'); print('batches against the training logs (equal, near, OTHER):', {n: q['match'].tolist() if bool(q['logged']) else 'no log' for n, q in M.items()});")
sub("len(ff) == C['windows'] or stop('feature files');","len(ff) == C['windows'] or stop('feature files'); [pinned(f) for f in ff];")
open(p,'w').write(s)
