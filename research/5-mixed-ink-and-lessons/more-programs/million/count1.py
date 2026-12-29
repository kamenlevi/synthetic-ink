"""lab million count1.py: how many made letters does a bank carry before its ink comes twice? The real planner with its ledger; no papyrus is read.   count1.py all|old SEED MAX
Two measures: STOCK = share of the bank's ink px taken two times or more; LETTERS = share of the ink in the last 100 letters that had been taken before."""
import sys, time, numpy as np, mill as M
which, seed, top = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); B = M.Bank(which); P = M.Plan(B, seed); tot = int(B.ink.sum()); t = time.process_time(); a, b, px, hit, pc = [], [], [], {}, []; print(which, 'ink px', tot, flush=True)
for n in range(1, top + 1):
    r = P.next(); a.append(r['again']); b.append(r['px']); pc.append(len(r['pieces']))
    if n % 100 == 0 or n == top:
        k = sum(int((v >= 2).sum()) for v in P.use); s, l = k / tot, sum(a[-100:]) / sum(b[-100:])
        for w, v in (('stock', s), ('letters', l)):
            for q in (.01, .1, .25): v >= q and hit.setdefault((w, q), n)
        if n % 500 == 0 or len(hit) == 6: print(f'{n} letters, {time.process_time() - t:.0f} core s: stock touched {sum(int((v > 0).sum()) for v in P.use) / tot:.1%}, taken twice {s:.2%}; again in the last 100 letters {l:.1%}; level {P.level}, outlines given up {P.bad}', flush=True)
        if len(hit) == 6: break
print('RESULT', which, 'seed', seed, {f'{w} {q:.0%}': n for (w, q), n in sorted(hit.items())}, 'levels raised at', P.ups[:4], f'ink px a letter {np.mean(b):.0f}, pieces {np.mean(pc):.1f}')
