import cProfile, pstats, time, numpy as np, join as J
t=time.process_time(); M=J.Maker(); print('load', round(time.process_time()-t,1)); g=np.random.default_rng(5); H=np.moveaxis(M.px(3,300,300,0),-1,0)
S=[M.shape(g)[0] for _ in range(3)]; p=cProfile.Profile(time.process_time); t=time.process_time(); p.enable()
for n,sd in enumerate(S):
    P,U=M.cover(sd,np.random.default_rng(n)); print('pieces px', [int(q[4].sum()) for q in P], 'left', int(U.sum()), 'of', int((sd<6).sum()), 'deepest', round(float(sd.min())))
    a,b,i=M.make(H,M.q[3],sd,n)
p.disable(); print('core s a letter', (time.process_time()-t)/3); pstats.Stats(p).sort_stats('tottime').print_stats(12)
