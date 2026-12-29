"""Same patches, both scans: film mass from the coarse scan of exactly the 28 patches where the fine scan gave 2 to 4 grey px."""
import sys,os,json; sys.path.insert(0,'code'); import numpy as np,ink,mach as M,patch as P,surf as SF; from scipy import ndimage as ndi
S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(M.pf(l))]; TB=[3,4,5,6,7,8.5]; rel=np.arange(-2,4.1,.5); fc=lambda V:SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6)); RE=[];CA={}
def prof(V,s_,th,bot): return np.array([SF.profile(V,bot,s_&(th>=x)&(th<y),rel,-1) if (s_&(th>=x)&(th<y)).sum()>60 else np.full(len(rel),np.nan) for x,y in zip(TB[:-1],TB[1:])])
for l in S:
    V=np.load(M.pf(l))['C'][6:23].astype(np.float32); lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; top,bot=fc(V); g=lambda V,t,b_:(V.min(0)>0)&np.isfinite(t)&(b_<15.5)&(t>.5); ok=g(V,top,bot); q=prof(V,ok&(lab==0),bot-top,bot); RE.append(np.nanmean(prof(V,ok&(lab==1),bot-top,bot)-q,0))
    for d in (.7,1.,1.3,1.6):
        D,_,_=ink.change(V,np.ones(lab.shape),dict(mass=1.,vary=0.,edge=0.,depth=-d,soak=.3))
        for m in (2.,4.,6.,9.): W=V+m*D; t1,b1=fc(W); o=g(V,t1,b1)&(lab==0); CA.setdefault((m,d),[]).append(np.nanmean(prof(W,o,b1-t1,b1)-q,0))
RE=np.array(RE); real=np.nanmean(RE,0); se=np.nanstd(RE,0)/len(RE)**.5; print(len(RE),'patches'); print('px below face',*[f'{x:5.1f}' for x in rel]); print('ink less bare',*[f'{x:5.1f}' for x in real]); print('error        ',*[f'{x:5.1f}' for x in se]); L=sorted((float((((np.nanmean(v,0)-real)/se)**2).sum()),k,np.nanmean(v,0)) for k,v in CA.items()); [print(f'  misfit {a:6.1f} mass {k[0]} depth {k[1]}',*[f'{x:5.1f}' for x in o]) for a,k,o in L[:6]]
