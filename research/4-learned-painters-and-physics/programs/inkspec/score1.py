"""
Scaling, 96 px crop, sigmoid, smoothing and quantiles = lab seen's cuts.score(), unchanged."""
import sys, time, glob; from build import *
A1 = [f'p{B}' for B in PS] + [f'{t}{K}' for t in 'vd' for K in KS] + ['am', 'gs', 'lv', 'all']; BIG = 'DISK/Prizes/inkspec'
def tables(S, J):
    """patterns for each half, learned once from the other half, kept on T9 (about 40 MB)"""
    os.makedirs(BIG, exist_ok=True); T = {}
    for h in (0, 1):
        f = f'{BIG}/PATTERNS_{h}.npz'
        if not os.path.exists(f): t = learn(S, J, bool(h)); np.savez(f + '.tmp.npz', va=t['v'][0], da=t['d'][0], db=t['d'][1], lam_v=t['lam_v'], lam_d=t['lam_d'], n=t['n']); os.replace(f + '.tmp.npz', f)
        z = np.load(f); T[bool(h)] = dict(v=(z['va'], z['va']), d=(z['da'], z['db']), n=z['n'], lam_d=z['lam_d'])
    return T
def lock(): t = open(f'{ME}/LOCK_R1.txt').read(); m = lambda f: hashlib.md5(open(f'{ME}/code/{f}', 'rb').read()).hexdigest(); assert 'the checker' in t and 'PASS' in t and all(m(f) in t for f in ('score1.py', 'build.py', 'arms.py', 'inkbase.py')), 'REFUSED: no PASS on file'
def run(pc):
    lock(); f = f'{ME}/out/R1_{pc}.npz'
    if os.path.exists(f): return
    import torch, proof as P, resource; torch.set_num_threads(1); t0 = time.time(); S, J = letters(); T = tables(S, J); lib = Lib(S, J); ms = {e: P.reader(e) for e in (511, 512, 513)}; R = {e: [] for e in ms}; CV = []; I = J[5 * pc:5 * pc + 5]
    for i in I:
        O, k, info = arms_r1(S, lib, i, T[bool(S.tune[i])]); n = list(O); V = np.moveaxis(np.stack([O[a] for a in n]), -1, 1); CV.append([info[f'p{B}'] for B in PS]); [R[e].append(score(m, px.smooth, V, n, [], S.st[S.win[i]], k, k)[0]) for e, (m, px) in ms.items()]
    np.savez(f + '.tmp.npz', r=np.array([R[e] for e in ms], np.float32), names=np.array(n), idx=I, place=S.place[I], cov=np.array(CV)); os.replace(f + '.tmp.npz', f); print('piece', pc, len(I), 'letters', len(n), 'arms', f'{time.time() - t0:.0f} s, processor {time.process_time():.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def words(r, n, pl, B=None):
    from read_clear import Boot
    a = {x: j for j, x in enumerate(n)}; E = []
    for e in r: pool = np.sort(e[:, [a['near'], a['far1'], a['far2']]].ravel()); E.append((np.searchsorted(pool, e, 'left') + np.searchsorted(pool, e, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); B = Boot(pl); d = lambda x, y, q=e: q[:, a[x]] - q[:, a[y]]; ref = d('own', 'own_t'); sh = lambda v: (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975))); t = sh(d('own_t', 'near')); ctl = B(ref)[1] > 0 and t[1] > -.25 and t[2] < .25; out = {}
    print('letters', len(pl), 'places', len(set(pl)), '| yardstick %+.3f [%+.3f, %+.3f]' % B(ref)[:3], '| plain twin %.2f [%.2f, %.2f]' % t, '| CONTROLS', 'PASS' if ctl else 'FAIL: NO WORDS')
    for x in A1:
        if x not in a: continue
        m, lo, hi = sh(d(x, x + '_t')); t = sh(d(x + '_t', 'near')); w = 'NO WORD' if not ctl else 'NO WORD: its twin moves' if t[1] < -.25 or t[2] > .25 else 'KEEPS IT' if m >= .8 and lo > .65 else 'HALF' if lo > .35 else 'LOSES IT' if hi < .35 else 'UNCLEAR'; out[x] = (w, m); print(f'  {x:5s} share {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | twin alone %+.2f [%+.2f, %+.2f]' % t + ' | arm itself minus near %+.2f' % sh(d(x, 'near'))[0] + ' | over the same twin, own = 1: %+.2f' % (d(x, x + '_t').mean() / d('own', x + '_t').mean()) + ' | readers ' + ' '.join('%+.2f' % (d(x, x + '_t', q).mean() / d('own', 'own_t', q).mean()) for q in E) + f' | {w}')
    has = [x for x in (f'p{b}' for b in PS) if x in out and not out[x][0].startswith('NO WORD')]; good = None
    for x in has[::-1]:
        if out[x][0] != 'KEEPS IT': break
        good = x
    ok_ = lambda x, v: x in out and not out[x][0].startswith('NO WORD') and out[x][1] >= v; print('PIECE SIZE:', good or ('none keeps it' if out['lv'][0] == 'KEEPS IT' else "can't be told from the missing brightness (lv: " + out['lv'][0] + ')'))
    def parts(t, v):          # the smallest K that reaches v, with every larger K that has a word reaching it too
        g = None
        for K in KS[::-1]:
            x = f'{t}{K}'
            if x not in out or out[x][0].startswith('NO WORD'): continue
            if out[x][1] < v: break
            g = K
        return g or ('more than 300' if ok_('all', v) else 'not reached by the patterns under 8 px at all')
    [print(f'PARTS ({t}): at least half with', parts(t, .5), '| nine tenths with', parts(t, .9)) for t in 'vd']; print('AMOUNTS:', {'KEEPS IT': 'enough', 'LOSES IT': 'not enough'}.get(out['am'][0], 'no clear answer (' + out['am'][0] + ')')); out['parts'] = {(t, v): parts(t, v) for t in 'vd' for v in (.5, .9)}; out['size'] = good; return ctl, out
def read():
    f = [f'{ME}/out/R1_{p}.npz' for p in range(24)]; all(map(os.path.exists, f)) or sys.exit('pieces missing'); z = [np.load(x) for x in f]; print('ink cover of the scored px, pieces of', PS, np.concatenate([q['cov'] for q in z]).mean(0).round(3)); words(np.concatenate([q['r'] for q in z], 1), [str(x) for x in z[0]['names']], np.concatenate([q['place'] for q in z]))
def test():
    # ranks fill up fast here (spread .05): a shift of .02 is about .2 of the yardstick, .1 about .85, .25 and more all of it
    g = np.random.default_rng(1); n = ['real', 'near', 'far1', 'far2', 'own', 'own_t'] + [a + t for a in A1 for t in ('', '_t')]; pl = np.array([f'p{j % 60}' for j in range(120)]); ok = []
    def go(**v): r = g.normal(.5, .05, (3, 120, len(n), 100)); [r.__setitem__((slice(None), slice(None), n.index(a)), r[:, :, n.index(a)] + x) for a, x in dict(real=.45, own=.4, **v).items()]; return words(np.clip(r, 0, 1), n, pl)
    c_, o = go(p64=.4, p32=.38, p16=.02, p8=.4, p8_t=.4, d10=.3, d30=.02, d100=.1, d300=.4, lv=.4, all=.4); ok.append(('pieces, patterns, controls', c_ and o['p64'][0] == 'KEEPS IT' and o['p8'][0].startswith('NO WORD') and o['p4'][0] == 'LOSES IT' and o['am'][0] == 'LOSES IT' and o['size'] == 'p32')); ok.append(('one lucky small K gives no answer', o['parts']['d', .5] == 100 and o['parts']['d', .9] == 300 and o['parts']['v', .5] == 'more than 300'))
    c_, o = go(p64=.02, lv=.02, all=.02, am=.4); ok.append(('without the brightness nothing keeps it: said so', o['size'] is None and o['parts']['v', .5].startswith('not reached') and o['am'][0] == 'KEEPS IT')); c_, o = go(own_t=-.3, p64=.4); ok.append(('a sinking twin voids every word', not c_ and all(v[0] == 'NO WORD' for k, v in o.items() if k in A1)))
    [print('PASS' if b else 'FAIL', a) for a, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': dict(read=read, test=test)[mode_]() if (mode_ := sys.argv[1]) in ('read', 'test') else run(int(sys.argv[2]))
