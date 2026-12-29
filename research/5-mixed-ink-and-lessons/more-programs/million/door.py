"""lab million door.py: made letters into the trainers that eat lab scale128's streams (big2.py, fam1.py: anything with at(k, V, L, A) as in real1.py's Stream).
Book  = a file of recipes (mill.py), each letter planned once.
Door(stream, book, share) = the same stream, but of every batch's 8 letter crops the last ones, share of all on average, are made letters, and as many of the 8 bare crops are bare twins (another letter's px never repeat; letter n and twin n go in together, same turn, mirror and brightness jitter). Rows that stay are the stream's own, bit for bit. Every recipe is used ONCE: a run longer than its book is refused.
Labels: ink (1) or bare (0) inside the outline, 255 = nothing learned everywhere else.
look = (a, c): the filter the judge fitted on 22 Dec 13:23:10 from grey values alone (.9, 1.75), laid on the finished crop; the scale is the filtered window's own. The REAL Paris 4 crops of the same arm must then go through it too: that is the trainer's part.

as a module: S = Door(R.Half(...), Book(FILE), .5); print(S.equal(STEPS)); Ahead([S], ..)"""
import sys, os, time, hashlib, json, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mill as M; N, OUT = M.N, M.OUT; md5f = lambda p: hashlib.file_digest(open(p, 'rb'), 'md5').hexdigest(); stop = lambda t: sys.exit(f'REFUSED: {t}'); PIX = 6656          # ink px of an average made letter of lab endless's count
PINS = {'LABS/realp4/code/p4pack.py': 'c2898bbeaef4d38c87964bfdf3d0da23'}


def save(R, f, which, seed, P):
    z = [p for r in R for p in r['pieces']]; np.savez_compressed(f, K=np.array([r['K'] for r in R]), hosts=np.array([r['hosts'] for r in R], np.int16), n=np.cumsum([0] + [len(r['pieces']) for r in R]), p=np.array([p[:9] for p in z], np.int16), A=np.array([p[9] for p in z]), again=np.array([r['again'] for r in R]), px=np.array([r['px'] for r in R]), ink=np.array([r['ink'] for r in R]), meta=json.dumps(dict(bank=which, seed=seed, bank_md5=md5f(f'{OUT}/BANK_P4A.npz'), mill=md5f(M.__file__), lib=md5f(f'{HERE}/mill.dylib'), ups=P.ups, bad=P.bad)))


class Book:
    def __init__(s, f):
        z = np.load(f); s.file = f; s.meta = json.loads(str(z['meta'])); s.a = {k: z[k] for k in ('K', 'hosts', 'n', 'p', 'A', 'again', 'px', 'ink')}; md5f(f'{OUT}/BANK_P4A.npz') == s.meta['bank_md5'] or stop('the bank changed since the book was planned'); md5f(f'{HERE}/mill.dylib') == s.meta['lib'] or stop('mill.dylib changed since the book was planned')
    def __len__(s): return len(s.a['K'])
    def __getitem__(s, i): a = s.a; q = range(a['n'][i], a['n'][i + 1]); return dict(K=a['K'][i], hosts=[tuple(int(v) for v in h) for h in a['hosts'][i]], pieces=[(*map(int, a['p'][j]), a['A'][j]) for j in q])
    def use(s, n):
        """how often the first n letters take each ink px, from the recipes alone -> counts of px taken 1, 2, .. times"""
        B = M.Bank(s.meta['bank']); u = np.zeros(B.ink.shape, np.uint8); E, D = M.E, M.D
        for i in range(n):
            r = s[i]; sd = np.pad(M.signed(np.unpackbits(r['K']).reshape(N, N)), E, constant_values=99.)
            for w, y, x, f, v, by, bx, cy, cx, A in r['pieces']: A = np.unpackbits(A)[:D * D].reshape(D, D) > 0; q = (w, slice(y - E, y + E + 1), slice(x - E, x + E + 1)); u[q] += M.turn(A & (sd[cy:cy + D, cx:cx + D] < M.RIM), f) & B.ink[q]
        return np.bincount(u[u > 0])


class Door:
    def __init__(s, stream, book, share, seed=0, look=None):
        0 < share <= 1 or stop('share'); s.b, s.book, s.share, s.seed, s.lk = stream, book, share, seed, look; s.paint = None; s.first = lambda k: int(np.floor(k * 8 * share + 1e-9)); s.st = None
        if look: f = f'{OUT}/LOOK_{look[0]}_{look[1]}.npy'; os.path.exists(f) or stop(f'first: door.py look {look[0]} {look[1]}'); s.st = np.load(f); s.filter = filt()
    def __getattr__(s, k):
        if k in ('b', '__setstate__', '__getstate__'): raise AttributeError(k)
        return getattr(s.b, k)
    def steps(s): return next(k for k in range(int(len(s.book) / (8 * s.share)) + 3, -1, -1) if s.first(k) <= len(s.book))
    def made(s, n):
        """letter and twin number n -> crops, labels, their windows' scales"""
        if s.paint is None: s.paint = M.Paint(M.Bank(plan=False))
        r = s.book[n]; a, b, qa, qb, K = s.paint.quick(r)
        if s.lk: a, b = (s.filter(v, *s.lk) for v in (a, b)); qa, qb = (tuple(s.st[h[0]]) for h in r['hosts'])
        return (a, np.where(K, 1, 255).astype(np.uint8), qa), (b, np.where(K, 0, 255).astype(np.uint8), qb)
    def at(s, k, V, L, A):
        s.b.at(k, V, L, A); i, j = s.first(k), s.first(k + 1); j <= len(s.book) or stop(f'step {k} asks for letter {j}, the book holds {len(s.book)}; no letter is shown twice')
        for m, n in enumerate(range(i, j)):
            r = np.random.default_rng([944000, s.seed, n]); g = r.standard_normal(3) * .1; t, f = int(r.integers(4)), r.random() < .5
            for row, (v, l, q) in zip((7 - m, 15 - m), s.made(n)): V[row], L[row] = v, l; A[row] = q[0], q[1], *g, t, f
    def equal(s, steps):
        """how many equally used letters are the lessons worth (Kish)? Real letters by the stream's own chances; made ones by px, a px taken twice counts as such"""
        n = s.first(steps); n <= len(s.book) or stop(f'{steps} steps need {n} letters, the book holds {len(s.book)}'); c = s.book.use(n); t = np.arange(len(c)); one = (c * t).sum() ** 2 / (c * t * t).sum() / (c * t).sum() * n; real = 0.; mix = np.diff(np.concatenate([[0], s.b.px.CMIX, [1.]]))[:3] if len(s.b.px.CMIX) == 2 else np.diff(np.concatenate([[0], s.b.px.CMIX])); top = 0.
        for b in range(3): p = np.diff(np.concatenate([[0], s.b.cb[:, b]])); m = np.array([len(q.ink[b]) for q in s.b.p], float); ok = m > 0; real += (mix[b] ** 2 * p[ok] ** 2 / m[ok]).sum(); top = max(top, (mix[b] * p[ok] / m[ok]).max())
        sh = s.share; all_ = 1 / ((1 - sh) ** 2 * real + sh ** 2 / one); return dict(steps=steps, letter_crops=8 * steps, made=n, real_crops=8 * steps - n, equal_real_alone=round(1 / real), equal_made_alone=round(one), equal_all=round(all_), most_used_real_letter_comes=round(top * (8 * steps - n)), ink_px_taken_more_than_once=f'{c[2:].sum() / c.sum():.1%}')


def filt():
    sys.path.insert(0, 'LABS/realp4/code'); import p4pack as P; md5f(P.__file__) == PINS[P.__file__] or stop('p4pack.py changed'); return P.look


def look(a, c, part=0, of=1):
    """each window's middle and spread after the filter, as p4pack.py measures them (look_st)"""
    f = filt(); B = M.Bank(plan=False); P = np.load(f'{M.KIT}/pap_0.npy', mmap_mode='r'); st = np.zeros((B.n, 2), np.float32)
    for w in range(part, B.n, of): p = np.unpackbits(np.array(P[w]), axis=-1).astype(bool); lo, m, hi = np.percentile(f(np.array(B.V[w]), a, c)[:, ::8, ::8][:, p[::8, ::8]], [25, 50, 75]); st[w] = m, max(hi - lo, 1)
    np.save(f'{OUT}/LOOK_{a}_{c}.npy', st); print('scales', len(st), 'middle', st[:, 0].mean().round(1), 'was', B.q[:, 0].mean().round(1), 'spread', st[:, 1].mean().round(1), 'was', B.q[:, 1].mean().round(1))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'plan': n, seed, f, which = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], (sys.argv[5:] or ['all'])[0]; B = M.Bank(which); P = M.Plan(B, seed, even=.05); t = time.process_time(); R = [P.next() for _ in range(n)]; save(R, f, which, seed, P); print(f'{n} recipes, {(time.process_time() - t) / n * 1e3:.0f} ms each, {os.path.getsize(f) / 1e6:.1f} MB, ink px taken again {sum(r["again"] for r in R) / sum(r["px"] for r in R):.2%}, level {P.level}, md5 {md5f(f)}')
    elif c == 'look': look(float(sys.argv[2]), float(sys.argv[3]))
