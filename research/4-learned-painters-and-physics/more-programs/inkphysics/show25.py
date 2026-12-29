"""show25.py : tune25's stored sums once more, now WITH THE BRIGHTNESS PLANE BY PLANE as marks: what the grey does across the stroke's border (edge24.py), the middle of a tight step (2 to 4 px inside less 2 to 4 px outside) and a wide one (4 to 9 inside less 6 to 13 outside), error = half their difference and .3. No net. Density and clearing are taken between the stored values by a straight line; every form at its own best density."""
import sys,json,os; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,tune25 as T,depth24 as D2
say=T.say; US=list(T.US); e=json.load(open('out/EDGE24.json')); M=np.array(e['mean']); U_=e['U']; tight=M[:,3]-M[:,6]; wide=M[:,1:3].mean(1)-M[:,8:10].mean(1); BU=(-2,-1,0,1,2,3,4); tg={u:((tight[U_.index(u)]+wide[U_.index(u)])/2,np.hypot((wide[U_.index(u)]-tight[U_.index(u)])/2,.3)) for u in BU}
z=np.load('out/TUNE25.npz',allow_pickle=True); K,S,S0=z['keys'],z['S'].astype(float),z['S0']; R_=T.target(); n0=lambda s:s/s[:,:,:1]; at={tuple(np.round(k,3)):n0(S[x]).mean(0) for x,k in enumerate(K)}; b0=n0(S0).mean(0); G=sorted({k[:4] for k in at}); RH=sorted({k[5] for k in at})
def sums(g,cl,rho):
    f=lambda c:(lambda a,w:(1-w)*at[(*g,c,RH[a])]+w*at[(*g,c,RH[a+1])])(*(lambda q:(int(min(np.floor(q),len(RH)-2)),q-min(np.floor(q),len(RH)-2)))(float(np.interp(rho,RH,range(len(RH)))))); return (1-cl)*f(0.)+cl*f(1.)
def fit(m): c,_=T.misfit(m,R_); b=sum(((m['bright'][US.index(u)]-tg[u][0])/tg[u][1])**2 for u in BU); return c,b
out=[]
for g in G:
    best=min((sum(fit(D2.marks(sums(g,cl,rho),b0))),cl,rho) for cl in (0,.25,.5,.75,1.) for rho in np.arange(RH[0],RH[-1]+.1,3)); m=D2.marks(sums(g,best[1],best[2]),b0); out.append((*best,g,m,*fit(m)))
out.sort(key=lambda q:q[0]); say('real ink, brightness: '+' '.join(f'{u:+d}:{tg[u][0]:+.2f}+-{tg[u][1]:.2f}' for u in BU)); say('misfit of all 22 marks = of the 15 + of the 7 of brightness')
for c,cl,rho,g,m,a,b in out[:12]+[q for q in out if q[3]==(.7,0.,0.,10.)]: say(f'  {c:6.1f} = {a:5.1f} + {b:5.1f} | cover {g[0]:.1f} cracks {g[1]:.0f} top {g[2]:+.0f} thick {g[3]:.0f} cleared {cl:.2f} density {rho:.0f} | bright '+' '.join(f'{m["bright"][US.index(u)]:+.2f}' for u in BU)+' | lost '+' '.join(f'{m["lost"][US.index(u)]:+.2f}' for u in (-1,0,1,2))+' | strength '+' '.join(f'{m["strength"][US.index(u)]:+.2f}' for u in range(-2,4)))
for name,(g,cl,rho) in {"the test page's own (cover .7, top 0, 10 um, nothing cleared, 112)":((.7,0.,0.,10.),0.,112.)}.items(): m=D2.marks(sums(g,cl,rho),b0); a,b=fit(m); say(f'{name}: {a+b:.1f} = {a:.1f} + {b:.1f}; bright '+' '.join(f'{m["bright"][US.index(u)]:+.2f}' for u in BU))
json.dump([(c,cl,rho,g) for c,cl,rho,g,*_ in out],open('out/SHOW25.json','w'))
