"""lab fine strength.py: does fine detail grow with a letter's strength, and how much do letters differ? From the saved statistics (C_*), layers 8-12, core.
Strength = brightness minus FAR spot 1; detail = log rms minus FAR spot 2: two different bare spots, so their luck isn't shared. CONTROL = the near bare spot put through the same sums. Only what the letter shows beyond the control belongs to ink.
Spread between letters = sqrt(var(letter - far 2) - var(near - far 2)): what is left after the papyrus' own scatter; places redrawn 2 000 x."""
import sys; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
Z = {s: R.load(s) for s in 'AB'}; Z['AB'] = {k: np.concatenate([Z[s][k] for s in 'AB']) for k in ('mean', 'fine', 'mid', 'place', 'tcore')}
for s in ('AB', 'A', 'B'):
    z = Z[s]; B = R.Boot(z['place']); W = B.W; m = z['mean'][:, :, 0, 8:13].mean(-1); F = {b: .5 * np.log(z[b][:, :, 0, 8:13].mean(-1)) for b in ('fine', 'mid')}; print(f"\n=== {s}: {len(m)} patches")
    rk = lambda v: (np.argsort(np.argsort(v)) / (len(v) - 1) - .5)
    for b, f in F.items():
        for nm, a in (('letter', 0), ('control: near bare', 1)):
            S, D = m[:, a] - m[:, 2], f[:, a] - f[:, 3]; q = np.quantile(S, [1 / 3, 2 / 3]); G = [S < q[0], (S >= q[0]) & (S < q[1]), S >= q[1]]; print(f'  {b.upper():4s} {nm:19s} by thirds of brightness ({", ".join(f"{S[g].mean():+.1f}" for g in G)} grey):', ' | '.join(t(R.Boot(z['place'][g])(D[g])) for g in G))
        # slope of detail on brightness, letter minus control, same redraws
        def sl(S, D, w): mS, mD = (w @ S) / w.sum(1), (w @ D) / w.sum(1); return ((w @ (S * D)) / w.sum(1) - mS * mD) / ((w @ S ** 2) / w.sum(1) - mS ** 2)
        one = np.ones((1, len(m))); d = [sl(m[:, a] - m[:, 2], f[:, a] - f[:, 3], w) for a in (0, 1) for w in (one, W)]; ci = lambda p, b: f'{p:+.4f} [{np.quantile(b, .025):+.4f}, {np.quantile(b, .975):+.4f}]'; print(f'  {b.upper():4s} detail per grey of brightness: letter {ci(d[0][0], d[1])} | control {ci(d[2][0], d[3])} | letter - control {ci(d[0][0] - d[2][0], d[1] - d[3])}')
        v = lambda x, w: (w @ x ** 2) / w.sum(1) - ((w @ x) / w.sum(1)) ** 2; e = lambda w: v(f[:, 0] - f[:, 3], w) - v(f[:, 1] - f[:, 3], w); g = lambda x: np.sign(x) * np.sqrt(abs(x)); p, bb = e(one)[0], e(W); print(f'  {b.upper():4s} spread between letters beyond papyrus (sd of the log): {g(p):+.3f} [{g(np.quantile(bb, .025)):+.3f}, {g(np.quantile(bb, .975)):+.3f}] | raw sd letter {np.std(f[:, 0] - f[:, 3]):.3f}, bare {np.std(f[:, 1] - f[:, 3]):.3f}')
    q = np.nanquantile(z['tcore'], [1 / 3, 2 / 3]); c = z['tcore']; G = [c < q[0], (c >= q[0]) & (c < q[1]), c >= q[1]]
    for nm, a in (('letter', 0), ('control: near bare', 1)): print(f'  FINE {nm:19s} by thirds of teacher value ({", ".join(f"{c[g].mean():.0f}" for g in G)}):', ' | '.join(t(R.Boot(z['place'][g])((F['fine'][:, a] - F['fine'][:, 3])[g])) for g in G))
    print('  bare FINE rms (grey) at those spots, near:', ' | '.join(f'{np.exp(F["fine"][g, 1]).mean():.2f}' for g in G), '; letter:', ' | '.join(f'{np.exp(F["fine"][g, 0]).mean():.2f}' for g in G))
