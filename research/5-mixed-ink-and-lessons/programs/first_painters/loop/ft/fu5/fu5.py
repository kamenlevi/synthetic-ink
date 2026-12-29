"""loop/ft/fu5/fu5.py: FU5 AGAINST PUB ON PARIS 4's CLEAR LETTERS (lab history's route 2, 22 Dec 04:00:52; the lead 04:03:48). December's one confirmed gain from paint (+.036, by the filed reads of that time) was measured on FAINT marks only. Does it hold on clear letters?
  tags                      the six finished readers, PUB and FU5, starts 511 to 513, as clear_calib2.fulls('P4B') names them (weights checked against DEV's md5s)
  read GO SCORES.npz OUT    once. Raw screen units, half P4B's 372 clear letters. FU5 minus PUB per start, first_look.gaps unchanged (places and starts, 95 %, one row)
                            BETTER = interval above 0, WORSE = below 0, else NOT SHOWN (three starts: only about 2 degrees of freedom, so a real gain can easily stay NOT SHOWN)
                            BESIDE, no word: the same for the letters brighter than their bare ground and for the rest (r5/BRIGHT_P4B.json)
  selftest
It promotes nothing; the letters were read before and are read again by round 5, so a gain needs fresh letters to be confirmed."""
import sys, os, json, numpy as np; D = 'LABS/first_painters/loop/ft'; sys.path[:0] = [D, D + '/clear', D + '/first']; import clear_calib2 as C, first_look as L
Q = L.Q; ME = os.path.abspath(__file__); LIST = f'{D}/clear/CLEAR2_P4B.json'; BR = f'{D}/r5/BRIGHT_P4B.json'; PIN = {C.__file__: '021698851115a9b967f4cab09d613681', L.__file__: '37f8c6171e62917123937a2a562597ff', LIST: 'd962f46328213ed1ad4d424136d4476b', BR: 'b42acfe4bbf556ac82ab5f2c6a402d1f'}
for p, h in PIN.items(): Q.md5f(p) == h or Q.stop(f'{p} changed')
def six(): F = C.fulls('P4B'); r = [(a, s, p, w) for a in ('PUB', 'FU5') for s, p, w in F[a]]; [s for _, s, _, _ in r] == [511, 512, 513] * 2 or Q.stop('not three starts each'); return r
def tags():
    r = six(); all(Q.md5f(p) == w for _, _, p, w in r) or Q.stop("a weight file is not DEV's"); print(' '.join(f'FULL:{p}' for _, _, p, _ in r))
def read(go, f, out):
    t = open(go).read() if os.path.exists(go) else ''; T = t.splitlines(); any('[the judge]' in l and 'FU5 ON CLEAR LETTERS MAY BE READ' in l and Q.md5f(ME) in l and '3b23fa1a' in l for l in T) or Q.stop('no line of the judge names this file'); any('[the checker' in l and '[the judge]' not in l and 'PASS' in l and Q.md5f(ME) in l for l in T) or Q.stop("no PASS of the checker's names this file"); os.path.exists(out + '.json') and Q.stop('read once already')
    z = np.load(f, allow_pickle=False); J = json.load(open(LIST))['letters']; pl = np.array([q['place'] for q in J]); str(z['half']) == 'P4B' and np.array_equal(z['place'], pl) or Q.stop('other letters'); nm = [str(n) for n in z['names']]; S = {}
    for a, s, p, w in six(): i = nm.index(f'FULL:{p}'); str(z['weight'][i]) == w or Q.stop('another weight'); S[a, s] = z['letter'][i] - z['bare'][i]
    G = np.stack([S['FU5', s] - S['PUB', s] for s in (511, 512, 513)]); B = json.load(open(BR)); [(q['n'], q['own']) for q in B['letters']] == [(q['n'], q['own']) for q in J] or Q.stop('brightness in another order'); b = np.array([q['step'] for q in B['letters']]) > 0; ln = lambda v: f"{v['gap']:+.4f} [{v['gap'] - v['hw']:+.4f}, {v['gap'] + v['hw']:+.4f}], starts {' / '.join(f'{x:+.4f}' for x in v['each'])}"
    g = L.gaps({'FU5': G}, pl, 1)['FU5']; w = 'BETTER' if g['gap'] > g['hw'] else 'WORSE' if g['gap'] < -g['hw'] else 'NOT SHOWN'; bs = {k: L.gaps({'FU5': G[:, m]}, pl[m], 1)['FU5'] for k, m in (('BRIGHTER', b), ('NOT BRIGHTER', ~b))}
    o = [f'FU5 minus PUB on the {len(pl)} CLEAR letters of P4B ({len(set(pl))} places), raw screen units, own 95 %: {ln(g)}: {w}', f"PUB itself: letter minus bare {np.mean([S['PUB', s].mean() for s in (511, 512, 513)]):+.4f}", *[f"beside, no word: {k} than their bare ground, {int(m.sum())} letters: {ln(bs[k])}" for k, m in (('BRIGHTER', b), ('NOT BRIGHTER', ~b))], 'Three starts give about 2 degrees of freedom: NOT SHOWN is no evidence against a gain. A gain only among the BRIGHTER letters is what a reader shows that learned brightness. Same letters as other reads tonight; only fresh letters can confirm it.']
    print('\n'.join(o)); json.dump(dict(word=w, main=g, beside=bs, scores=Q.md5f(f), code=Q.md5f(ME)), open(out + '.json', 'x'), indent=1); open(out + '.log', 'w').write('\n'.join(o) + '\n')
def selftest():
    import tempfile, io, contextlib; d = tempfile.mkdtemp(dir='TMP'); r = np.random.default_rng(5); J = json.load(open(LIST))['letters']; pl = np.array([q['place'] for q in J]); b = np.array([q['step'] for q in json.load(open(BR))['letters']]) > 0; six_ = six(); u = {p: r.normal(0, .02) for p in set(pl)}; ok = []
    def mk(f, gain, who):
        bare = r.uniform(.4, .6, (6, len(pl))); x = bare + .15 + r.normal(0, .03, bare.shape) + np.array([u[p] for p in pl]); x[3:] += gain * who + r.normal(0, .002, (3, 1)); np.savez(f, letter=x, bare=bare, names=np.array([f'FULL:{p}' for _, _, p, _ in six_]), weight=np.array([w for *_, w in six_]), place=pl, half='P4B', start=511)
    def run(*a):
        q = io.StringIO()
        try:
            with contextlib.redirect_stdout(q): read(*a)
            return q.getvalue()
        except SystemExit as e: return 'STOP ' + str(e)
    go = d + '/GO'; mk(d + '/a.npz', .05, np.ones(len(pl))); mk(d + '/b.npz', .06, b); mk(d + '/c.npz', 0., np.ones(len(pl))); E = f'[the judge] FU5 ON CLEAR LETTERS MAY BE READ {Q.md5f(ME)} (114) 3b23fa1a\n'; P = f'[the checker] PASS {Q.md5f(ME)}\n'
    ok.append(run(go, d + '/a.npz', d + '/o').startswith('STOP')); open(go, 'w').write(E); ok.append(run(go, d + '/a.npz', d + '/o').startswith('STOP')); open(go, 'w').write(P); ok.append(run(go, d + '/a.npz', d + '/o').startswith('STOP')); open(go, 'w').write(E + P)
    t = run(go, d + '/a.npz', d + '/o'); print(t); ok.append(': BETTER' in t); ok.append(run(go, d + '/a.npz', d + '/o').startswith('STOP')); run(go, d + '/b.npz', d + '/p'); j = json.load(open(d + '/p.json'))['beside']; ok.append(j['BRIGHTER']['gap'] > .04 and abs(j['NOT BRIGHTER']['gap']) < .02); ok.append(': NOT SHOWN' in run(go, d + '/c.npz', d + '/q')); print('selftest fu5', ok); return all(ok)
if __name__ == '__main__': sys.exit(0 if selftest() else 1) if sys.argv[1] == 'selftest' else dict(tags=tags, read=read)[sys.argv[1]](*sys.argv[2:])
