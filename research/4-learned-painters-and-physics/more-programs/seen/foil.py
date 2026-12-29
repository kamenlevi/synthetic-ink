""""""
import sys, os, hashlib; HRE = 'LABS/seen'; ARG = sys.argv[1:]; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); PIN = {'probe.py': 'ec49ee2d331850a3927b0580661a69bc', 'disorder.py': '0d371904a3389caab0883c5afdbce003'}; assert all(md5f(f'{HRE}/code/{f}') == h for f, h in PIN.items()), 'a pinned file changed'
P4, P5 = {'__name__': 'p4'}, {'__name__': 'p5'}
for d_, f_ in ((P4, 'probe.py'), (P5, 'disorder.py')): sys.argv = ['x', 'none']; exec(open(f'{HRE}/code/{f_}').read().rsplit("if __name__ ==", 1)[0], d_)
np, side, tabs, c, QS = (P5[a] for a in ('np', 'side', 'tabs', 'c', 'QS')); ROWS = ('parent', 'page', 'ink', 'blank', 'pagefew', 'ink139'); BARE = ('near', 'far1', 'far2'); ARMS = ('tile8', 'tile8m', 'step8', 'tile16', 'noise1', 'turn90', 'fine35', 'twin'); NS = 60; STARTS = (511, 512, 513, 514); POD = 'LABS/first_painters/data/pod_out/c1222-r5-{s}/out/out'
def spots(S, i, q):
    n5, V5, k, *_ = P5['probes'](S, i, q); n4, V4, *_ = P4['probes'](S, i, q); D = dict(zip(n5, V5)); D['fine35'] = dict(zip(n4, V4))['b0_2x0']; D['twin'] = D['own_t']; return {a: D[a] for a in (*BARE, *ARMS)}, k          # neither the letter nor its pasted copy is taken along
def run7(s):
    s = int(s); t = open(f'{HRE}/GO_FOIL.txt').read(); assert '[the painter lab]' in t and 'ROUND 5 IS READ' in t.upper() and '[the checker]' in t and 'PASS' in t and md5f(f'{HRE}/code/foil.py') in t, 'REFUSED: no go on file'
    import json, time, resource; sys.path.insert(0, 'LABS/fasteval/code'); sys.modules.pop('probe', None); import probe as Q; assert Q.md5f(Q.__file__) == 'cbdbe6de73e5f8797881f7a268527358'; Q.PUB = {**Q.PUB, 514: ('mix-0b-b', 'bb50891c262543a7d1562a71f0362914')}; R2, px, a2, torch = Q.frozen(); torch.set_num_threads(1); d = POD.format(s=s); M = {'START': Q.reader(s, px, a2, torch).eval()}; W = {}; t0 = time.time()
    for r in ROWS:
        g = f'r5{r}A_p{s}_b{s}'
        if not os.path.exists(f'{d}/{g}.pt'): assert r == 'ink139', f'missing {g}'; continue
        J = json.load(open(f'{d}/{g}.json')); assert J['start'] == s and J['weights'] == Q.md5f(f'{d}/{g}.pt'), g; n = Q.reader(s, px, a2, torch); n.load_state_dict(torch.load(f'{d}/{g}.pt', map_location='cpu')); M[r] = n.eval(); W[r] = J['weights']
    S = side(); q = tabs(); J_ = S.J[:NS]; R = []
    for i in J_:
        O, k = spots(S, i, q); a, b = S.st[S.win[i]]; x = (torch.from_numpy(np.stack(list(O.values()))[:, :, c, c].copy()).float() - a) / b; kk = k[c, c]; o = []
        for n in M.values():
            with torch.no_grad(): p = torch.sigmoid(torch.cat([n(z) for z in x.split(2)])).numpy()
            o.append([np.quantile(px.smooth(v.reshape(96, 96))[kk], QS) for v in p])
        R.append(o)
    f = f'{HRE}/out/tmp_foil_{s}.npz'; np.savez(f, r=np.array(R, np.float32), rows=np.array(list(M)), arms=np.array(list(O)), place=S.place[J_], idx=J_, weights=json.dumps(W)); os.replace(f, f'{HRE}/out/FOIL_{s}.npz'); print('start', s, np.array(R).shape, f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def ranks(r):
    """(spots, rows, arms, 100) -> mean rank among the same reader's bare px"""
    E = np.zeros(r.shape[:3])
    for j in range(r.shape[1]): pool = np.sort(r[:, j, :3].ravel()); E[:, j] = (np.searchsorted(pool, r[:, j], 'left') + np.searchsorted(pool, r[:, j], 'right')).mean(-1) / 2 / len(pool)
    return E
def read7(Z=None):
    sys.path[:0] = ['LABS/learned/code']; from read_clear import Boot; Z = Z or [dict(np.load(f'{HRE}/out/FOIL_{s}.npz')) for s in STARTS]; rows = [str(x) for x in Z[0]['rows'] if all(str(x) in [str(y) for y in z['rows']] for z in Z)]; arms = [str(x) for x in Z[0]['arms']]; assert all(np.array_equal(z['place'], Z[0]['place']) for z in Z); B = Boot(Z[0]['place']); D = {}
    for r in rows: D[r] = np.stack([(lambda e: e - e[:, :1])(ranks(z['r'])[:, [str(x) for x in z['rows']].index(r)]) for z in Z])          # starts, spots, arms: minus the near spot
    f = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; print('spots', len(Z[0]['place']), 'places', len(set(Z[0]['place'])), 'starts', len(Z)); out = {}; A = {a: arms.index(a) for a in ARMS}
    for r in rows: print(f'{r}: arm minus untouched near spot, mean of the starts'); [print(f'   {a:7s} {f(D[r][:, :, A[a]].mean(0))} | starts ' + ' '.join('%+.3f' % v for v in D[r][:, :, A[a]].mean(1))) for a in ARMS]
    for r in rows:
        if r in ('START', 'parent'): continue
        g = {a: D[r][:, :, A[a]] - D['parent'][:, :, A[a]] for a in ARMS}; tw = max(abs(D[x][:, :, A['twin']].mean()) for x in (r, 'parent')); t, m = g['tile8'], g['tile8m']; up = all(B(v.mean(0))[1] > 0 and (v.mean(1) > 0).all() for v in (t, m)) and t.mean() >= .05; dn = all(B(v.mean(0))[2] < 0 and (v.mean(1) < 0).all() for v in (t, m)) and t.mean() <= -.05; out[r] = 'NO WORD: its plain twin moves' if tw >= .05 else 'TAUGHT TORN PAPYRUS' if up else 'LESS FOOLED THAN THE PARENT' if dn else 'NO DIFFERENCE SHOWN'
        print(f'{r} minus parent | ' + ' | '.join(f'{a} {f(v.mean(0))}' for a, v in g.items()) + ' | starts on tile8 ' + ' '.join('%+.3f' % v for v in t.mean(1)) + f' | {out[r]}')
    return out
def test7():
    ok = []; S = side(); O, k = spots(S, S.J[0], tabs()); X = S.x(S.J[0]); ok += [('no letter among the crops', list(O) == [*BARE, *ARMS] and not any(np.array_equal(v, X[0]) for v in O.values()) and all((v[:, S.sd[S.J[0]] >= 6] == X[1][:, S.sd[S.J[0]] >= 6]).all() for a, v in O.items() if a in ARMS))]
    g = np.random.default_rng(2); rows = ('START', 'parent', 'page', 'ink', 'blank'); ar = [*BARE, *ARMS]; Z = []
    for s in STARTS: r = np.clip(g.normal(.4, .05, (60, 5, len(ar), 100)), 0, 1); [r.__setitem__((slice(None), rows.index(a), ar.index(b)), r[:, rows.index(a), ar.index(b)] + v) for a, b, v in (('page', 'tile8', .06), ('page', 'tile8m', .06), ('ink', 'tile8', .06), ('blank', 'twin', .1))]; Z.append(dict(r=r, rows=np.array(rows), arms=np.array(ar), place=np.array([f'p{i % 40}' for i in range(60)])))
    o = read7(Z); ok.append(('planted answers come back', o == dict(page='TAUGHT TORN PAPYRUS', ink='NO DIFFERENCE SHOWN', blank='NO WORD: its plain twin moves')))
    try: run7(511); ok.append(('refuses without a go', False))
    except (AssertionError, FileNotFoundError): ok.append(('refuses without a go', True))
    [print('PASS' if b else 'FAIL', a) for a, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test7() if ARG[0] == 'test' else read7() if ARG[0] == 'read' else run7(ARG[1])
