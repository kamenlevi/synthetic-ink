import mill as M, time, sys
B = M.Bank(); P = M.Plan(B, 1); Q = M.Paint(B); R = [P.next() for _ in range(20)]; print('go', flush=True); t = time.process_time(); [Q.quick(r) for _ in range(6) for r in R]; print('ms', (time.process_time() - t) / 120 * 1e3)
