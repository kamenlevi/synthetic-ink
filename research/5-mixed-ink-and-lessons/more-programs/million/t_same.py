"""quick() against make(): the same bits? 25 letters"""
import mill as M, numpy as np, time
B = M.Bank(); P = M.Plan(B, 2); Q = M.Paint(B); R = [P.next() for _ in range(25)]; bad = G = 0; T = [0, 0]
for r in R:
    t = time.process_time(); a = Q.make(r); T[0] += time.process_time() - t; t = time.process_time(); b = Q.quick(r); T[1] += time.process_time() - t; bad += not all((np.asarray(a[i]) == np.asarray(b[i])).all() for i in range(5)); g = max(np.abs(a[i].astype(int) - b[i]).max() for i in (0, 1)); G = max(G, g)
print('PASS' if G <= 1 else 'FAIL', f'quick() = make() to {G} grey level (rounding), {bad} of 25 letters not bit for bit | ms', [round(t / 25 * 1e3, 1) for t in T]); print('drawn again in another order:', all((Q.quick(R[i])[0] == x).all() for i, x in [(j, Q.quick(R[j])[0]) for j in (9, 3, 20)]))

x = Q.px(3, 500, 500, 0, 40); o = np.empty_like(x); M.LIB.wide_test(M.ptr(x), M.ptr(o)); e = M.blur(x, 4.); q = slice(16, -16); print(f'half-size blur against the full one: gap {np.abs(o - e)[q, q].std():.2f} grey (spread of the blurred picture {e[q, q].std():.1f}, of the picture {x[q, q].std():.1f})')
