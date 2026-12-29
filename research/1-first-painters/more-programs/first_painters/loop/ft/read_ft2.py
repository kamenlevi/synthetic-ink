"""loop/ft/read_ft2.py (read_ft.py 4cb04212 + missing(): an incomplete set is named and not read): the judge of the short fine-tune (the test page). lab fasteval's score_v3.py is imported and its lines (orders, ties, leave-one-out, word) are used as they are, with three changes:
(1) the sign slip is fixed: half-widths use the scale's SIZE; (2) a scale that is not clearly above 0 is NOT CALIBRATED (its place-bootstrap 95 % interval must lie above 0); (3) no left-out batch blocks: every start has its own batches, so the spread between starts already holds the batch noise.
A gap = mean over the starts; half-width = 1.96 x sqrt(places^2 + spread between starts^2 / starts), the spread pooled over the painted arms, as in the probe.
  known FILE PUBNAME:SAVED[:HALF] ...   the scorer's known-answer test: finished readers against DEV_<HALF>.npz, letter by letter
  control GO OUT F511 F512 F513   the POSITIVE CONTROL: AR clearly above PUB
  read GO OUT DIR   the calibration, once | selftest"""
import sys, os; sys.path.insert(0, 'LABS/fasteval/code'); import probe as Q, score_v3 as V3, numpy as np, json
Q.md5f(V3.__file__) == 'cb4426dcb25527559f3682d413ce47df' or Q.stop('score_v3.py'); ME = os.path.abspath(__file__); BBS = (511, 512, 513); _table = Q.table; _probe_lines = V3._lines
def lines(S, pl, full):
    BL = {h: {a: np.repeat(v[None], 4, 0) for a, v in S[h].items()} for h in S}; Q.lines = _probe_lines
    pts = [(a, h) for h in S for a in S[h] if a != 'PUB' and '@' not in a]; Z = {h: Q.Places(pl[h]) for h in S}; y = np.array([full[h][a] for a, h in pts]); D = {(a, h): (S[h][a] - S[h]['PUB']).mean(0) for a, h in pts}; x = np.array([Z[h].f(D[a, h]) for a, h in pts]); k = float(x @ y / (x @ x))
    b = np.stack([(Z[h].W @ Z[h].pm(D[a, h])) / (Z[h].W @ np.sqrt(Z[h].n)) for a, h in pts]); kb = (b * y[:, None]).sum(0) / (b ** 2).sum(0); lo, hi = np.percentile(kb, [2.5, 97.5]); up = bool(k > 0 and lo > 0)
    if k > 0: o, J = V3.lines(S, pl, BL, full); abs(J['slope'] - k) < 1e-9 or Q.stop('two scales')
    else: o, J = [f'SCALE {k:.3f}: not above 0; the checks below are not made'], dict(slope=k, P1=False, P2=False, P3=False, P4=False, word='NOT CALIBRATED')
    J.update(scale_ci=[float(lo), float(hi)], scale_up=up); o.insert(1, f'SCALE ABOVE 0: {k:.3f} [{lo:.3f}, {hi:.3f}] over the places -> ' + ('PASS' if up else 'FAIL'))
    if not up: J['word'] = 'NOT CALIBRATED'
    if o[-1].startswith('THE WORD'): o.pop()
    for h in S: o.append(f'BESIDE, each start on its own, {h}, arm - PUB in screen units: ' + '; '.join(f'{a} ' + ' / '.join(f'{Z[h].f(v):+.4f}' for v in S[h][a] - S[h]['PUB']) for a in S[h] if a != 'PUB'))
    o.append(f"THE WORD: {J['word']}" + ('' if J['word'] == 'CALIBRATED' else ' (this test ranks nothing)')); return o, J
def lock(go, phrase):
    t = open(go).read() if os.path.exists(go) else ''; '[the judge]' in t and phrase in t and Q.md5f(ME) in t and '3b23fa1a' in t or Q.stop(f"no line of the judge's with '{phrase}', this file's md5 and (114) 3b23fa1a")
def load(f, half): z = np.load(f, allow_pickle=False); str(z['half']) == half and all(map(Q.even, z['place'])) or Q.stop(f'{f}: other half or an odd place'); return {str(n): z['letter'][i] - z['bare'][i] for i, n in enumerate(z['names'])}, z['place'], int(z['start'])
def known(f, *q):
    z = np.load(f, allow_pickle=False); half = str(z['half']); D = np.load(f'{Q.P4D}/devscores/DEV_{half}.npz', allow_pickle=False); (D['place'] == z['place']).all() or Q.stop('other letters'); nm, N = [str(x) for x in z['names']], [str(x) for x in D['names']]; ok = []
    for p in q:
        a, b = p.rsplit('=', 1); i, j = nm.index(a), N.index(b); d = max(np.abs(z['letter'][i] - D['letter'][j]).max(), np.abs(z['bare'][i] - D['bare'][j]).max()); ok.append(d <= 1e-4); print(f'KNOWN ANSWER {b}: largest difference over {len(z["place"])} letters {d:.1e} (bar 1e-4) ->', 'PASS' if ok[-1] else 'FAIL')
    sys.exit(0 if all(ok) else 1)
def control_word(g): return 'POSITIVE CONTROL PASS' if g['value'] - g['hw'] > 0 and min(g['each']) > 0 else 'POSITIVE CONTROL FAIL'
def gap1(a, b, pl):
    """one gap, the spread between starts from this gap alone"""
    Z = Q.Places(pl); d = a - b; e = [Z.f(x) for x in d]; sp = Z.sd(d.mean(0)); vb = float(np.var(e, ddof=1)); return dict(value=float(np.mean(e)), hw=1.96 * float(np.sqrt(sp ** 2 + vb / len(e))), each=e, places=sp, starts=(vb / len(e)) ** .5)
def control(go, out, *fs):
    lock(go, 'POSITIVE CONTROL MAY BE READ'); os.path.exists(out + '.json') and Q.stop('read once already'); X = [load(f, 'P4A') for f in fs]; [x[2] for x in X] == list(BBS) or Q.stop('the three starts'); A, P, S = (np.stack([x[0][n(s)] for x, s in zip(X, BBS)]) for n in (lambda s: f'AR_p{s}_b{s}', lambda s: f'PUB_p{s}_b{s}', lambda s: 'START')); pl = X[0][1]; g, h = gap1(A, P, pl), gap1(P, S, pl); w = control_word(g)
    o = [f"AR - PUB after the short fine-tune, P4A even letters: {g['value']:+.4f} [{g['value'] - g['hw']:+.4f}, {g['value'] + g['hw']:+.4f}], each start {' / '.join(f'{v:+.4f}' for v in g['each'])} (full test +.1430 [+.1169, +.1691])", f"BESIDE: PUB trained on - PUB untouched {h['value']:+.4f} +- {h['hw']:.4f}", w]; print('\n'.join(o)); open(out + '.log', 'w').write('\n'.join(o) + '\n'); json.dump(dict(gap=g, beside=h, word=w, code=Q.md5f(ME)), open(out + '.json', 'w'), indent=1)
def missing(d):
    """the readers the calibration needs and does not have, by name only; no score is looked at"""
    rot = {511: 512, 512: 513, 513: 511}; o = []
    for half in ('P4A', 'P4B'):
        for s in BBS:
            f = f'{d}/S_{half}_{s}.npz'; need = [f'{a}_p{s}_b{s}' for a in ['PUB'] + [a for a in Q.HALF if Q.HALF[a] == half and a != 'PUB']] + [f'{a}_p{s}_b{rot[s]}' for a, h in Q.REPS if h == half]
            if not os.path.exists(f): o.append(f'{half} start {s}: no score file'); continue
            with np.load(f, allow_pickle=False) as z: have = {str(n) for n in z['names']}
            o += [f'{half} start {s}: {n}' for n in need if n not in have]
    return o
def full_test(half, pl, arms):
    D = np.load(f'{Q.P4D}/devscores/DEV_{half}.npz', allow_pickle=False); (D['place'] == pl).all() or Q.stop('dev scores: other letters'); nm = [str(x).split('__') for x in D['names']]; g = D['letter'] - D['bare']; Z = Q.Places(pl); o = {}
    for a in arms:
        c = {'PUB': 'MB'}.get(a, 'R2' + a if any(q[1] == 'R2' + a for q in nm) else a); i = [j for j, q in enumerate(nm) if q[1] == c and q[3] in ('s511', 's512', 's513')]; i or Q.stop(f'no full-test score for {a}'); o[a] = Z.f(g[i].mean(0))
    return {a: v - o['PUB'] for a, v in o.items()}
def read(go, out, d):
    lock(go, 'FT CALIBRATION MAY BE READ'); os.path.exists(out + '.json') and Q.stop('read once already'); V3.orders(); V3.chance() or Q.stop('a random test passes too often'); S, pl, full = {}, {}, {}; rot = {511: 512, 512: 513, 513: 511}
    gone = missing(d)
    if gone: print('NOT READ, INCOMPLETE: the calibration needs every arm at every start. Missing: ' + '; '.join(gone) + '. No number was computed and nothing was written; the one read is still unused.'); sys.exit(3)
    for half in ('P4A', 'P4B'):
        X = [load(f'{d}/S_{half}_{s}.npz', half) for s in BBS]; pl[half] = X[0][1]; arms = ['PUB'] + [a for a in Q.HALF if Q.HALF[a] == half and a != 'PUB']; full[half] = full_test(half, pl[half], arms)
        S[half] = {a: np.stack([x[0][f'{a}_p{s}_b{s}'] for x, s in zip(X, BBS)]) for a in arms} | {a + '@2': np.stack([x[0][f'{a}_p{s}_b{rot[s]}'] for x, s in zip(X, BBS)]) for a, h in Q.REPS if h == half}
    o, J = lines(S, pl, full); print('\n'.join(o)); open(out + '.log', 'w').write('\n'.join(o) + '\n'); json.dump(dict(J, code=Q.md5f(ME)), open(out + '.json', 'w'), indent=1, default=float); np.savez(out + '_letters.npz', **{f'{h}__{n}': v for h in S for n, v in S[h].items()})
def selftest():
    r = np.random.default_rng(3); tr = eval('dict(' + V3.re.search(r'tr = dict\((.*?)\)\n', V3.inspect.getsource(Q.selftest)).group(1) + ')')
    def world(noise, sgn=1, gain=.5):
        pl = {h: np.array([f'{h}{i // 10}' for i in range(800)]) for h in ('P4A', 'P4B')}; S = {h: {} for h in pl}; full = {h: {} for h in pl}
        for a, v in tr.items():
            for h in (('P4A', 'P4B') if a == 'PUB' else (Q.HALF[a],)):
                b = np.random.default_rng(1).normal(0, .05, 800); full[h][a] = v
                for n in [a] + ([a + '@2'] if (a, h) in Q.REPS else []): S[h][n] = np.stack([b + sgn * gain * v + r.normal(0, noise) + r.normal(0, .02, 800) for _ in range(3)])
        return lines(S, pl, full)
    W = [world(.0005) for _ in range(20)]; n = sum(j['word'] == 'CALIBRATED' for _, j in W); print('\n'.join(W[0][0][:6])); ok = [n >= 16]; print('a sound test passes', n, 'of 20 made-up worlds')
    _, J = world(.03); ok.append(J['word'] == 'NOT CALIBRATED' and not J['P1']); o, J = world(.0005, -1); ok.append(J['word'] == 'NOT CALIBRATED' and not J['scale_up']); _, J = world(.0005, gain=0.); ok.append(J['word'] == 'NOT CALIBRATED')
    b = r.normal(0, .05, 800); pl = np.array([f'p{i // 10}' for i in range(800)]); mk = lambda v: np.stack([b + v + r.normal(0, .02, 800) for _ in range(3)]); ok += [control_word(gap1(mk(.05), mk(0), pl)).endswith('PASS'), control_word(gap1(mk(0), mk(0), pl)).endswith('FAIL'), control_word(gap1(mk(-.05), mk(0), pl)).endswith('FAIL')]; ok.append(len(missing('/nowhere')) == 6); print('FT SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__': c, a = (sys.argv + [''])[1], sys.argv[2:]; sys.exit(0 if selftest() else 1) if c == 'selftest' else dict(known=known, control=control, read=read)[c](*a)
