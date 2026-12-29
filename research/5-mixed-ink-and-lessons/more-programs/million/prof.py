import cProfile, pstats, time, sys, resource, subprocess, os, mill as M
B = M.Bank(); P = M.Plan(B, 1); R = [P.next() for _ in range(15)]; Q = M.Paint(B); p = cProfile.Profile(time.process_time); p.enable(); [Q.make(r) for r in R]; p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(9)
p = cProfile.Profile(time.process_time); p.enable(); [P.next() for _ in range(15)]; p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(12)
print('peak GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9); print(subprocess.run(['footprint', str(os.getpid())], capture_output=True, text=True).stdout[:900])
