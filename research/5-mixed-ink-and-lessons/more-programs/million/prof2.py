"""where C's time goes: join() alone on one letter's boxes, 40 times"""
import mill as M, numpy as np, time
B = M.Bank(); P = M.Plan(B, 1); Q = M.Paint(B); R = [P.next() for _ in range(6)]; J = []; f = Q.fast; Q.fast = lambda X, A, at: (J.append((X, A, at)), f(X, A, at))[1]; [Q.make(r) for r in R]; t, w = time.process_time(), time.time(); [f(*j) for _ in range(4) for j in J]; n = 4 * len(J); print(f'join alone {(time.process_time() - t) / n * 1e3:.1f} ms cpu, {(time.time() - w) / n * 1e3:.1f} ms wall, pieces {np.mean([len(j[0]) for j in J]):.1f}')
