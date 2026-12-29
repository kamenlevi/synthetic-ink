"""lab inkspec score2.py (the test page): run FIRST LAST (letters, saved ten by ten) | check | read | test. Score, pool, words = score1.py 89261981, unchanged"""
import sys; import score1; from score1 import *; from build2 import *
A2 = ['ar', 'ba'] + list(SC) + ['lv', 'am']; score1.A1 = A2
def lock2(): t = open(f'{ME}/LOCK_R2.txt').read(); m = lambda f: hashlib.md5(open(f'{ME}/code/{f}', 'rb').read()).hexdigest(); assert 'the checker' in t and 'PASS' in t and all(m(f) in t for f in ('score2.py', 'build2.py', 'score1.py', 'build.py', 'arms.py', 'inkbase.py')), 'REFUSED: no PASS on file'
def run2(a, b):
    lock2(); import torch, proof as P, resource; torch.set_num_threads(1); S, J = letters(); ms = {e: P.reader(e) for e in (511, 512, 513)}
    for p in range(a, b):
        f = f'{ME}/out/R2_{p}.npz'
        if os.path.exists(f): continue
        R = {e: [] for e in ms}; I = J[10 * p:10 * p + 10]; t0 = time.process_time()
        for i in I: O, k = arms_r2(S, i); n = list(O); V = np.moveaxis(np.stack([O[x] for x in n]), -1, 1); [R[e].append(score(m, px.smooth, V, n, [], S.st[S.win[i]], k, k)[0]) for e, (m, px) in ms.items()]
        np.savez(f + '.tmp.npz', r=np.array([R[e] for e in ms], np.float32), names=np.array(n), idx=I, place=S.place[I]); os.replace(f + '.tmp.npz', f); print('piece', p, len(I), 'letters', len(n), 'arms', f'processor {time.process_time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def band(x, k): w = np.where(k[..., None], x - HB_(x, 20.), 0)[18:110, 18:110]; F = np.abs(np.fft.fft2(w, axes=(0, 1))) ** 2; q = np.fft.fftfreq(92); q = np.hypot(q[:, None], q[None]); return float(np.sqrt(F[(q > 1 / 7) & (q <= 1 / 3)][:, 8:14].sum()))
def check():
    S, J = letters(); ok = []
    for i in J[[0, 25, 50, 75, 100]]:
        O, k = arms_r2(S, i); h = lambda x: (x - HB_(x, 8.))[k][:, 4:14].ravel(); s = {a: band(O[a], k) for a in O}; c = lambda a, b: np.corrcoef(h(O[a]), h(O[b]))[0, 1]; q = (s['ar'] / s['own_t'], s['ba'] / s['own'], c('ar', 'own'), c('ba', 'own_t'), c('ar', 'near'), s['own'] / s['own_t'], s['s50'] / s['own'], s['s200'] / s['own']); ok.append(abs(q[0] - 1) < .05 and q[2] > .8); print('ok ' if ok[-1] else 'BAD', 'letter', int(i), 'strength ar/bare %.3f, ba/ink %.3f | follows: ar its ink %.2f, ba its bare %.2f, ar the host %.2f | ink/bare %.2f | s50, s200 over own %.2f %.2f' % q)
    print('CHECK', 'PASS' if all(ok) else 'FAIL', sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)
def ans(c, o):
    c = c and o['lv'][0] == 'KEEPS IT' and o['am'][0] == 'LOSES IT'; print('R1 REPEATS (lv keeps, am loses):', c); a, b = o['ar'][0], o['ba'][0]; print('ARRANGEMENT:', 'NO WORDS' if not c else 'ENOUGH' if a == 'KEEPS IT' and b == 'LOSES IT' else 'THE STRENGTH COUNTS TOO' if a in ('HALF', 'LOSES IT') else 'UNCLEAR', f'(ar {a}, ba {b})'); print('RANGE: strengths that keep it:', sorted([1.] + [SC[x] for x in SC if o[x][0] == 'KEEPS IT']) if c else 'NO WORDS')
def read2(): z = [np.load(f'{ME}/out/R2_{p}.npz') for p in range(12)]; ans(*words(np.concatenate([q['r'] for q in z], 1), [str(x) for x in z[0]['names']], np.concatenate([q['place'] for q in z])))
def test2():
    import io, contextlib; g = np.random.default_rng(1); n = ['near', 'far1', 'far2', 'own', 'own_t'] + [a + t for a in A2 for t in ('', '_t')]; pl = np.array([f'p{j % 60}' for j in range(120)]); ok = []
    for v, want in ((dict(ar=.4, s70=.4, s140=.4), ('ENOUGH', '[0.7, 1.0, 1.4]')), (dict(ar=.05, ba=.05), ('COUNTS TOO', '[1.0]')), (dict(ar=.4, ba=.4), ('UNCLEAR', '[1.0]'))):
        r = g.normal(.5, .05, (3, 120, len(n), 100)); [r.__setitem__((slice(None), slice(None), n.index(a)), r[:, :, n.index(a)] + x) for a, x in dict(own=.4, lv=.4, **v).items()]; o = io.StringIO()
        with contextlib.redirect_stdout(o): ans(*words(np.clip(r, 0, 1), n, pl))
        ok.append(all(w in o.getvalue() for w in want)); print('PASS' if ok[-1] else 'FAIL', want)
    sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': a = sys.argv; run2(int(a[2]), int(a[3])) if a[1] == 'run' else dict(check=check, read=read2, test=test2)[a[1]]()
