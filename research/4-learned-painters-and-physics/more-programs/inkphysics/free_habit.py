"""free_habit.py: IS THE FACE FREER UNDER INK, on all three scrolls, and does that end at the stroke's edge (ink's doing) or run on beside it (the place)? Labels opened before: development; what is learned on 0139 (known) may be carried to the others. Numbers of free.py, each less its window's mean, in spreads of bare cells."""
import sys,json,os,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,pub,patch as P,rd; from scipy import ndimage as ndi
H=pub.H; A='DISK/Prizes/atra9'; NM=['has a face','face layer','DIP OUTSIDE','grey at +3','peak grey','roughness','thickness','GREY OUTSIDE','grey inside','FREE share']; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); BI=[(-99,-12),(-12,-4),(-4,4),(4,12),(12,24),(24,48),(48,96),(96,999)]; OUT={}
for nm in ('0139','0841','0009B'):
    D=[]
    for f in sorted(glob.glob(f'{H}/big/FREE/{nm}_*.npz')):
        z=np.load(f); pk,i=str(z['pk']),int(z['i']); lab=rd.win(f"{A}/{pk}/b0.npy",i); I,J=FE.cells(lab); g=z['G']; ok=ndi.binary_erosion(np.pad(g[...,0]>.3,1,constant_values=True))[1:-1,1:-1]; a=ok&(I>.6)&(I+J>.9); b=ok&(J>.9)&(I<.02)
        if a.sum()<4 or b.sum()<50: continue
        ink=lab==1; d=np.where(ink,-ndi.distance_transform_edt(ink),ndi.distance_transform_edt(~ink))[8::16,8::16]; D.append((g,ok&(I+J>.9),a,b,d))
    sd=np.sqrt(np.mean([d[0][d[3]].var(0) for d in D],0)); w=np.array([d[2].sum()**.5 for d in D]); M=np.array([(d[0][d[2]].mean(0)-d[0][d[3]].mean(0))/sd for d in D]); m=np.average(M,axis=0,weights=w); r=np.random.default_rng(0); B=np.array([np.average(M[j],axis=0,weights=w[j]) for j in (r.integers(0,len(D),len(D)) for _ in range(500))]); OUT[nm]=m.tolist(); print(f'\nPHerc {nm}, {len(D)} windows. Ink less bare, spreads:',', '.join(f'{k} {x:+.2f} [{lo:+.2f}, {hi:+.2f}]' for k,x,lo,hi in zip(NM,m,*np.percentile(B,(2.5,97.5),0))))
    print('  px from the edge   ',' '.join(f'{("<" if a<-50 else "")+str(b if a<-50 else a)+("" if a<-50 else " to "+str(b) if b<900 else "+"):>11s}' for a,b in BI))
    for q in (2,7,9,4,6):
        R=[]
        for g,ok,a,b,d in D: far=ok&(d>96); R.append([((g[...,q][ok&(d>=u)&(d<v)].mean()-g[...,q][far].mean())/sd[q] if (ok&(d>=u)&(d<v)).sum()>3 and far.sum()>30 else np.nan) for u,v in BI])
        R=np.array(R); print(f'  {NM[q]:18s} ',' '.join(f'{x:+.2f}+-{e:.2f} ' for x,e in zip(np.nanmean(R,0),np.nanstd(R,0)/np.sqrt(np.isfinite(R).sum(0)))))
json.dump(OUT,open(f'{H}/out/FREE_HABIT.json','w'))
