"""T1: how often do rank_ft.rank (nine candidates) and first_look.gaps (2 shown, 6 shared) give a false word when every painter is EQUAL? Made-up worlds only; the real functions imported unchanged.
Noise: per start, every reader (candidates and DVA4) has its own whole-reader offset sd `st` (a training run's luck) + place noise + letter noise. DVA4's runs are SHARED by all gaps."""
import sys, os, numpy as np
sys.path.insert(0,'LABS/first_painters/loop/ft'); sys.path.insert(0,'LABS/first_painters/loop/ft/first')
import rank_ft as R, first_look as FL
pl=np.array([f'p{i//10}' for i in range(807)]); g=np.array([i//10 for i in range(807)]); NP=g.max()+1
def world(r,names,st,pn=.02,ln=.10,teach_bad=None):
    # pn: per place x reader effect (common to starts), ln: per letter x reader x start
    o={}
    for n in names:
        pe=r.normal(0,pn,NP)[g]
        o[n]=np.stack([pe+r.normal(0,st)+r.normal(0,ln,807) for _ in range(3)])
    return o
C=list(R.CAND); N=int(sys.argv[1]) if len(sys.argv)>1 else 300
print('noise sd of a training run | rank: worlds with a false word (aim 5%) | any BETTER | >=3 false words at once | first look: an interval misses 0')
for st in (.0005,.002,.004,.008):
    a=b=c=f=0
    for i in range(N):
        r=np.random.default_rng([11,int(st*1e5),i]); W=world(r,C+['DVA4'],st); J=R.rank(W,pl,2.,.01); w=[v['word'] for v in J['rows'].values()]
        k=sum(x!='NO DIFFERENCE SHOWN' for x in w); a+=k>0; b+='BETTER' in w; c+=k>=3
        D={n:W[n]-W['DVA4'] for n in C[:2]}; f+=any(abs(v['gap'])>v['hw'] for v in FL.gaps(D,pl,6).values())
    print(f'{st:.4f} | {a/N:.3f} | {b/N:.3f} | {c/N:.3f} | {f/N:.3f}',flush=True)
