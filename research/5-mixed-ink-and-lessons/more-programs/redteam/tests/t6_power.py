"""T6: would the first look / the ranking SEE a painter that really is better? Made-up worlds, the real functions. One candidate truly leads by G (full-test units); the screen shows G x .35 (the control: +.050 on the screen for +.143 in the full test).
Noise: letters/places of a painter-against-painter gap (sp) and a training run's luck (st). (sp, st) pairs bracket what the control printed (AR - PUB: places .0090, starts .0037; PUB - START: .0011, .0017).
'mix' = the same interval with the t factor's degrees of freedom shared between places (many) and starts (few), Welch's rule."""
import sys, numpy as np; from scipy import stats
sys.path[:0]=['LABS/first_painters/loop/ft','LABS/first_painters/loop/ft/first']
import rank_ft as R, first_look as FL; Q=R.Q
g=np.arange(807)//10; NP=g.max()+1; pl=np.array([f'p{i}' for i in g]); Z=Q.Places(pl); SC=.35; N=int(sys.argv[1])
def one(D,m,nE):   # D: starts x letters, list -> (current hw, mix hw, gaps)
    E={c:np.array([Z.f(v) for v in d]) for c,d in D.items()}; vb=np.mean([np.var(e,ddof=1) for e in E.values()]); df=len(E)*2; o={}
    for c,e in E.items():
        sp=Z.sd(D[c].mean(0)); s2=sp**2+vb/3; dm=s2**2/((vb/3)**2/df+sp**4/(len(Z.u)-1)); o[c]=(e.mean(),stats.t.ppf(1-.05/2/m,df)*s2**.5,stats.t.ppf(1-.05/2/m,dm)*s2**.5)
    return o
print('interval factor t: first look (2 shown, shared over 6)',round(stats.t.ppf(1-.05/12,4),2),'| round of 6',round(stats.t.ppf(1-.05/12,12),2),'| nine',round(stats.t.ppf(1-.05/18,18),2),'| no small-sample cost, 6 rows',round(stats.norm.ppf(1-.05/12),2))
for sp,st in ((.0025,.0015),(.0035,.0025),(.005,.0035)):
    for nm,k,m in (('first look, 2 of 6',2,6),('round of 6',6,6),('nine',9,9)):
        fw=[0,0]; hw=[[],[]]; hit={G:[0,0] for G in (.02,.03,.045,.06)}
        for i in range(N):
            r=np.random.default_rng([6,int(sp*1e5),k,i]); teach=r.normal(0,st/2**.5,3)
            D={c:np.stack([r.normal(0,1,NP)[g]*0+0 for _ in range(1)]) for c in range(k)}
            for c in range(k): pe=r.normal(0,1,NP)[g]; pe=pe/Z.sd(pe)*sp; D[c]=np.stack([pe+r.normal(0,st/2**.5)-teach[s] for s in range(3)])
            o=one(D,m,k)
            for a in (0,1): fw[a]+=any(abs(v[0])>v[1+a] for v in o.values()); hw[a].append(o[0][1+a]/SC)
            for G in hit:
                for a in (0,1): hit[G][a]+=o[0][0]+G*SC>o[0][1+a]
        print(f'sp {sp}, st {st} | {nm:18s} | half-width, full-test units {np.mean(hw[0]):.3f} (mix {np.mean(hw[1]):.3f}) | false word {fw[0]/N:.3f} (mix {fw[1]/N:.3f}) | a true gain is called BETTER: '+', '.join(f'+{G:.3f}: {h[0]/N:.0%} ({h[1]/N:.0%})' for G,h in hit.items()),flush=True)
