"""loop/ft/rank_round.py: the test page, one later round's candidate painters against today's painter (DVA4) with the CALIBRATED short fine-tune. The maths, the controls and the words are rank_ft.py's (b0a6bd87), unchanged; only the list of candidates comes from a file. Read once a round.
  list ROUND CANDIDATES.tsv STATEDIR OUT.txt        the training list: every candidate of ROUND that passed T0, three starts; refuses while one of them is unfinished
  rank LIST GO CALIB.json PINS.txt OUT S511 S512 S513 R511 R512 R513
  names LIST | selftest"""
import sys, os, json, csv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rank_ft as R, numpy as np
Q, F, ME = R.Q, R.F, os.path.abspath(__file__); Q.md5f(R.__file__) == 'b0a6bd87294a9658f07d962a62547643' or Q.stop('rank_ft.py'); END = ('T0OK', 'BROKEN', 'STOPPED')
def mklist(rnd, tsv, state, out):
    C = [c for c in csv.DictReader(open(tsv), delimiter='\t') if c['round'] == rnd]; C or Q.stop('no candidate of ' + rnd); os.path.exists(out) and Q.stop('the list is fixed already')
    st = {c['name']: (json.load(open(f"{state}/{c['name']}.json"))['state'] if os.path.exists(f"{state}/{c['name']}.json") else 'NEW') for c in C}; left = [n for n, s in st.items() if s not in END]
    if left: print('WAITS FOR', *left); sys.exit(3)
    ok = [c for c in C if st[c['name']] == 'T0OK']; ok or Q.stop('no candidate of this round passed T0'); L = []
    for c in ok:
        Q.md5f(c['version']) == c['version_md5'] or Q.stop(c['name'] + ': version file'); V = json.load(open(c['version'])); Q.md5f(V['dir'] + '/dv.py') == V['dv_md5'] and Q.md5f(V['dials']['A']) == V['dials_md5']['A'] or Q.stop(c['name'] + ': dv.py or dials'); L.append(f"NEW={c['name']}:{V['dir']}:{V['dials']['A']}")
    open(out, 'x').write(''.join(f'{x} {s} {s}\n' for s in R.BBS for x in L)); print('LIST', rnd, len(ok), 'candidates', Q.md5f(out), 'dropped at T0:', *([n for n, s in st.items() if s != 'T0OK'] or ['none']))
def names(lst):
    T = [l.split() for l in open(lst) if l.strip()]; N = list(dict.fromkeys(t[0][4:].split(':')[0] for t in T)); sorted((n, s) for n in N for s in map(str, R.BBS)) == sorted((t[0][4:].split(':')[0], t[1]) for t in T) and all(t[1] == t[2] for t in T) and R.TEACH not in N or Q.stop('the list is not every candidate at the three starts'); return N
def use(N, rnd): R.CAND = {n: rnd for n in N}; R.ME = ME
def selftest():
    import tempfile; ok = []; pl = np.array([f'p{i // 10}' for i in range(800)]); b = np.random.default_rng(1).normal(0, .05, 800)
    for n in (1, 4, 6):
        N = [f'c{i}' for i in range(n)]; use(N, 'rX'); w = lambda r, tr: {c: np.stack([b + tr.get(c, 0.) + r.normal(0, .002) + r.normal(0, .02, 800) for _ in R.BBS]) for c in N + [R.TEACH]}
        J = R.rank(w(np.random.default_rng(0), {N[-1]: .03}), pl, 2., .01); k = sum(any(v['word'] != 'NO DIFFERENCE SHOWN' for v in R.rank(w(np.random.default_rng([7, n, i]), {}), pl, 2., .01)['rows'].values()) for i in range(200)); ok += [J['pick'] == N[-1], J['rows'][N[-1]]['word'] == 'BETTER', set(J['rows']) == set(N), k <= 20]; print(n, 'candidates: a false word in', k, 'of 200 made-up worlds (aim 10)')
    H = os.path.dirname(ME); d = tempfile.mkdtemp(); C = [c for c in csv.DictReader(open(f'{H}/../CANDIDATES.tsv'), delimiter='\t')]; old = open(f'{H}/LIST_r1r2.txt').read().split('\n')
    for r in ('r1', 'r2'): mklist(r, f'{H}/../CANDIDATES.tsv', f'{H}/../state', f'{d}/{r}'); got = open(f'{d}/{r}').read().split('\n'); ok += [[l for l in old if l and l[4:].split(':')[0] in {c['name'] for c in C if c['round'] == r}] == [l for l in got if l], names(f'{d}/{r}') == [c['name'] for c in C if c['round'] == r]]
    s = tempfile.mkdtemp(); p = os.fork()
    if p == 0: sys.stdout = open(os.devnull, 'w'); mklist('r2', f'{H}/../CANDIDATES.tsv', s, f'{d}/none')
    ok.append(os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) == 3 and not os.path.exists(f'{d}/none')); print('RANK ROUND SELFTEST', 'PASS' if all(ok) else 'FAIL', ok); return all(ok)
if __name__ == '__main__':
    c, a = sys.argv[1], sys.argv[2:]
    if c == 'selftest': sys.exit(0 if selftest() else 1)
    if c == 'list': mklist(*a)
    if c == 'names': print(*names(a[0]))
    if c == 'rank': use(names(a[0]), os.path.basename(a[0])[5:-4]); Q.md5f(a[0]) == open(a[0] + '.md5').read().split()[0] or Q.stop('LIST is not the one fixed before training'); R.main(*a[1:]); import glob; H = os.path.dirname(ME); print('These letters have now judged', 9 + sum(len(names(f)) for f in glob.glob(H + '/LIST_r[0-9]*.txt') if not f.endswith('LIST_r1r2.txt') and os.path.exists(H + '/RANK_' + os.path.basename(f)[5:-4] + '.json')), 'candidate painters.')
