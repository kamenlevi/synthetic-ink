import numpy as np
from scipy import stats
for nm,e in (('AR-PUB',[0.04548576732359262,0.04721956680489727,0.05732887176887854]),('PUB-START',[0.005748135220424771,1.8715500521515333e-05,0.0019492233420711819])): print(nm,'sd of one start',round(np.std(e,ddof=1),5),'standard error over 3',round(np.std(e,ddof=1)/3**.5,5))
r=np.random.default_rng(0); N=20000
def ftr(g,pl,gs,orders,share):      # gs = spread of a gap between runs; start part none
    a=r.normal(0,gs/2**.5,(N,4,3,orders)).mean(3); d=np.stack([a[:,1]-a[:,0],a[:,2]-a[:,3],a[:,0]-a[:,3]],1); vb=d.var(2,ddof=1).mean(1); h=stats.t.ppf(1-.05/2/share,6)*np.sqrt(pl**2+vb/3); return (d[:,0].mean(1)+r.normal(0,pl,N)+g>h).mean()
for pl in (.002,.004,.009):
  for gs in (.003,.0064):
    print(f'FTR places {pl} run-gap sd {gs}:',' | '.join(f'orders {o} share {s}: '+'/'.join(f'{ftr(g,pl,gs,o,s):.2f}' for g in (.010,.0175,.035)) for o in (1,2) for s in (3,1)))
def rank(g,pl,gs,shown,m,n=3):
    a=r.normal(0,gs/2**.5,(N,shown+1,n)); d=a[:,1:]-a[:,:1]; vb=d.var(2,ddof=1).mean(1); h=stats.t.ppf(1-.05/2/m,shown*(n-1))*np.sqrt(pl**2+vb/n); return (d[:,0].mean(1)+r.normal(0,pl,N)+g*.35>h).mean()
for pl,gs in ((.0025,.0015),(.0035,.0025),(.005,.0035),(.0035,.0064),(.009,.0064)): print('ranking, true +.030 full:',pl,gs,'first look',round(rank(.03,pl,gs,2,6),2),'round of six',round(rank(.03,pl,gs,6,6),2),'| +.045:',round(rank(.045,pl,gs,2,6),2),round(rank(.045,pl,gs,6,6),2))
