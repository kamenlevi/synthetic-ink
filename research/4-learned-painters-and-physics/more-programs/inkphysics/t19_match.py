"""Is the sheet under ink only thicker, or denser inside? Coarse scan, open half: columns of EQUAL thickness compared, ink against bare 16-60 px away, depth counted from the written (bottom) face."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,surf as SF; from scipy import ndimage as ndi
R=json.load(open('out/OPEN_WINDOWS.json')); rng=np.random.default_rng(5); C=[r for r in R if r[7]>.03]; rng.shuffle(C); C=C[:int(sys.argv[1])]; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; TB=[3,4,5,6,7,8.5]; rel=np.arange(-3,9.5,.5); O=[]; H=[]
for r in C:
    V=np.asarray(v[r[5]][r[6]]).astype(np.float32); b=np.asarray(P.label(r[5],r[6])); ink=b==1; dist=ndi.distance_transform_edt(~ink); top,bot=SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6)); ok=(V.min(0)>0)&np.isfinite(top)&(bot<15.5)&(top>.5); a,q=ok&ink,ok&(b==0)&(dist>16)&(dist<60); th=bot-top; o=np.full((len(TB)-1,len(rel)),np.nan); w=np.zeros(len(TB)-1); H.append([[(s&(th>=x)&(th<y)).sum()/max(s.sum(),1) for x,y in zip([0]+TB,TB+[99])] for s in (a,q)]+[[ok[ink].mean(),ok[(b==0)&(dist>16)&(dist<60)].mean()]+[0]*4+[bot[a].mean()]*1])
    for j,(x,y) in enumerate(zip(TB[:-1],TB[1:])):
        s,t=a&(th>=x)&(th<y),q&(th>=x)&(th<y); w[j]=min(s.sum(),t.sum())
        if w[j]>300: o[j]=SF.profile(V,bot,s,rel,-1)-SF.profile(V,bot,t,rel,-1)
    O.append((o,w))
A=np.array([o for o,_ in O]); W=np.array([w for _,w in O]); print(len(C),'windows. ink less bare, equal thickness; depth below the written face in px:'); print('  thickness   ',*[f'{x:5.1f}' for x in rel[::2]])
for j in range(len(TB)-1): k=np.isfinite(A[:,j,0]); m=np.nanmean(A[k,j],0); s=np.nanstd(A[k,j],0)/k.sum()**.5; print(f'  {TB[j]}-{TB[j+1]} px    ',*[f'{x:5.1f}' for x in m[::2]],f'  error {s[8]:.1f} n {k.sum()}')
h=np.array([[x[0],x[1]] for x in H]).mean(0); print('share of columns by thickness: <3, 3-4, 4-5, 5-6, 6-7, 7-8.5, >8.5  ink',h[0].round(3).tolist(),'bare',h[1].round(3).tolist()); print('columns with a sheet: ink %.3f bare %.3f'%tuple(np.mean([x[2][:2] for x in H],0)))
