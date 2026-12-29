"""Mass and depth of the film from the COARSE scan alone, the same way as t22 in the fine one: an even film laid into bare papyrus 16 to 60 px from the ink, faces found again, equal thickness, against ink less bare."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,surf as SF,ink; from scipy import ndimage as ndi
R=json.load(open('out/OPEN_WINDOWS.json')); rng=np.random.default_rng(5); C=[r for r in R if r[7]>.03]; rng.shuffle(C); C=C[:int(sys.argv[1])]; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; TB=[3,4,5,6,7,8.5]; rel=np.arange(-2,4.1,.5); MS=(2.,4.,6.,9.,13.); DS=(.4,.8,1.2,1.6); RE=[]; CA=[]; t=time.time()
def prof(V,s_,th,bot): return [SF.profile(V,bot,s_&(th>=x)&(th<y),rel,-1) if (s_&(th>=x)&(th<y)).sum()>300 else np.full(len(rel),np.nan) for x,y in zip(TB[:-1],TB[1:])]
fc=lambda V:SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6))
for r in C:
    V=np.asarray(v[r[5]][r[6]])[:,128:-128,128:-128].astype(np.float32); b=np.asarray(P.label(r[5],r[6])); ink_=b==1; dist=ndi.distance_transform_edt(~ink_)[128:-128,128:-128]; b=b[128:-128,128:-128]; I=b==1; top,bot=fc(V); g=lambda V,t,b_:(V.min(0)>0)&np.isfinite(t)&(b_<15.5)&(t>.5); B=(b==0)&(dist>16)&(dist<60)
    if I.sum()<4000 or B.sum()<20000: continue
    ok=g(V,top,bot); a=prof(V,ok&I,bot-top,bot); q=prof(V,ok&B,bot-top,bot); RE.append(np.array(a)-np.array(q)); row=np.full((len(DS),len(MS),len(TB)-1,len(rel)),np.nan); big=ndi.binary_dilation(B,iterations=3)
    for i,d in enumerate(DS):
        D,_,_=ink.change(V,big,dict(mass=1.,vary=0.,edge=0.,depth=-d,soak=.3))
        for j,m in enumerate(MS): W=V+m*D; t1,b1=fc(W); o=g(V,t1,b1)&B; row[i,j]=np.array(prof(W,o,b1-t1,b1))-np.array(q)
    CA.append(row)
RE,CA=np.array(RE),np.array(CA); me=np.nanmean(RE,1); mc=np.nanmean(CA,3); real=me.mean(0); se=me.std(0,ddof=1)/len(me)**.5; Cv=np.cov(me.T)/len(me)+.1*np.diag(np.diag(np.cov(me.T)/len(me))); iC=np.linalg.inv(Cv); print(len(me),'windows',f'{time.time()-t:.0f}s'); print('px below the face',*[f'{x:5.1f}' for x in rel]); print('ink less bare    ',*[f'{x:5.1f}' for x in real]); print('error            ',*[f'{x:5.1f}' for x in se]); L=[]
for i,d in enumerate(DS):
    for j,m in enumerate(MS): o=mc[:,i,j].mean(0); r=o-real; L.append((float(r@iC@r),m,d,o))
L.sort(key=lambda x:x[0]); print('chi2 for',len(rel),'numbers, mass (grey px), depth (px)'); [print(f'  {x[0]:7.1f}  mass {x[1]:4.1f} depth {x[2]:.1f}   ',*[f'{y:5.1f}' for y in x[3]]) for x in L[:8]]
