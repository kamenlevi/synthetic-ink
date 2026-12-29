"""dev9e.py: DEVELOPMENT, epoch 9's stored numbers, no label in any rule but 'real'. (1) COUNTER-EXAMPLES: the marks of the ink-free changes (seam, roll, rough) are added to the noise with great weight, so the rule must read ink by what these do NOT do. (2) ROUNDS: the net's loudest tenth picks the lesson, the new score picks it again, up to 4 rounds, with and without calculated ink as anchor. Shown: rule alone and beside the net."""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,dev9 as D; from scipy.linalg import cho_factor,cho_solve
t0=time.time(); A,P=D.S_('0139'),D.S_('P4'); f4=np.float32; ST={'384':np.arange(640,1024),'fine':np.arange(1024,1360),'384 to 48':np.arange(640,1360),'all':np.arange(1360)}; fm=lambda r:f'{r[0]:+.4f} [{r[1][0]:+.3f}, {r[1][1]:+.3f}]'
def cov(B): B=B-B.mean(0); return (B.T@B/len(B)).astype(f4)
def score(s,st,job,L0=30.):
    """job(ctx) -> direction v; returns r for picks and lots, whole windings left out"""
    c=ST[st]; L=f4(L0*len(c)/1360); E=np.eye(len(c),dtype=f4); O=np.zeros(len(s.g)); OL=np.zeros(len(s.l['g'])) if s.l else None
    for f in s.F:
        te=np.isin(s.wi,f); o=~te; tl=np.isin(s.l['wi'],f) if s.l else None; T=s.T[~np.isin(s.tb,f)][:,c]; Xo=s.X[o][:,c]; B=np.concatenate([s.l['X'][~tl][:,c],T]) if s.l else np.concatenate([Xo,T]); S0=cov(B); F0=cho_factor(S0+L*E)
        def mark(k): d,q,w=s.A[k]; m=~np.isin(w,f); return d[m][:,c].mean(0),cov(q[m][:,c])
        v=job(dict(mark=mark,S0=S0,F0=F0,L=L,E=E,X=Xo,Y=s.Y[o],g=s.g[o]/s.g[o].std(),o=o,s=s,c=c,tl=tl)); z=(B@v).std(); O[te]=s.X[te][:,c]@v/z
        if s.l: OL[tl]=s.l['X'][tl][:,c]@v/z
    return O,OL
def ink(kinds,counter=(),kap=0.):
    def job(x):
        n=lambda m:m/np.sqrt(m@cho_solve(x['F0'],m)); M=[x['mark'](k) for k in kinds]; m=np.mean([n(a) for a,_ in M],0); S=f4(.5)*(x['S0']+np.mean([b for _,b in M],0))+x['L']*x['E']
        for k in counter:
            if k in x['s'].A: a=n(x['mark'](k)[0]); S=S+f4(kap)*np.outer(a,a)
        return cho_solve(cho_factor(S.astype(f4)),m)
    return job
def loud(sel):
    def job(x): q=sel[x['o']]; hi=x['X'][q>=np.quantile(q,.9)]; m=hi.mean(0)-x['X'][q<=np.quantile(q,.5)].mean(0); return cho_solve(cho_factor(f4(.5)*(x['S0']+cov(hi))+x['L']*x['E']),m)
    return job
def real(x): q=x['X'][x['Y']==1]; return cho_solve(cho_factor(f4(.5)*(x['S0']+cov(q))+x['L']*x['E']),q.mean(0)-x['X'][x['Y']==2].mean(0))
gA,gL,gP=A.g/A.g.std(),A.l['g']/A.l['g'].std(),P.g/P.g.std(); C=(A.c,A.cl,P.c); own=[C[0](gA),C[1](gL),C[2](gP)]
def show(lab,a,b,K=.5): r=(a[0],a[1],b[0]); G=(gA,gL,gP); print(f'{lab:44s} | '+' | '.join(f'{C[j].val(C[j](r[j])):.3f} {fm(C[j].diff(C[j](G[j]+K*r[j]),own[j]))}' for j in range(3)),flush=True)
print(f'loaded {time.time()-t0:.0f}s; rule alone, gain beside the net at K .5: picks 0139 | lots 0139 | Paris 4')
two=lambda st,job:(score(A,st,job),score(P,st,job))
for st in ('384','384 to 48','all'):
    show(f'REAL {st}',*two(st,real)); show(f'film+smooth {st}',*two(st,ink(('film','smooth'))))
    for cn,co in (('seam',('seam',)),('seam, roll, rough',('seam','roll','rough'))): show(f'film+smooth {st}, counter {cn}',*two(st,ink(('film','smooth'),co,1e3)))
    show(f'seam {st}, counter roll, rough',score(A,st,ink(('seam',),('roll','rough'),1e3)),(np.zeros(len(P.g)),None))
i384=two('384',ink(('film','smooth'))); print('rounds of self-teaching (fine stages); then with calculated ink 384 as anchor')
for anchor in (0,1):
    sA,sP=(gA+anchor*.5*i384[0][0],gP+anchor*.5*i384[1][0])
    for k in range(4): a,b=score(A,'fine',loud(sA)),score(P,'fine',loud(sP)); sA,sP=gA+a[0]+anchor*.5*i384[0][0],gP+b[0]+anchor*.5*i384[1][0]; show(f'round {k+1}, anchor {anchor}',(a[0]+anchor*.5*i384[0][0],a[1]+anchor*.5*i384[0][1]),(b[0]+anchor*.5*i384[1][0],None),1.)
print(f'{time.time()-t0:.0f}s')
