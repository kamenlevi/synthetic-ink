"""where.py: does REAL ink sit where my generator lays it? On the two strange scrolls (labels opened before: development): cells sorted by the layer at which I find the written face, and by how thick the found 'sheet' is (over 11 layers: two sheets pressed together, the face is then probably wrong). Real ink's mark (ink less bare of the same window AND class) against made ink's mark in the same class; also how much of real ink lies in each class."""
import sys,json,os; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]; s=lambda m:' '.join(f'{x:+.2f}' for x in m)
for n,packs in (('0841',['new0841a']),('0009B',['new0009b','new0009b2'])):
    D=[]
    for pk in packs:
        lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
        for i in range(len(lab)):
            z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=er(z['n']); I,J=FE.cells(np.asarray(lab[i])); g=np.load(f'{H}/big/D2/G_{pk}_{i}.npz')['G']
            if ok.sum()>=200: D.append((z['X'],np.load(f'{H}/big/D2/R_{pk}_{i}.npz')['Y'],g,ok,ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02),ok&(z['full']>.9)))
    sd=np.sqrt(np.mean([BE.level(x,ok)[ok].var(0) for x,_,_,ok,_,_,_ in D],0)); Z=[(BE.level(d[0],d[3],sd),BE.level(d[1],d[3],sd)) for d in D]; aG=np.concatenate([d[2][d[4]] for d in D]); bG=np.concatenate([d[2][d[5]][::5] for d in D])
    print(f'\nPHerc {n}: real ink cells {len(aG)}; found face layer 10/50/90 %: ink {np.nanpercentile(aG[:,1],[10,50,90]).round(1).tolist()} bare {np.nanpercentile(bG[:,1],[10,50,90]).round(1).tolist()}; thickness ink {np.nanpercentile(aG[:,3],[10,50,90]).round(1).tolist()} bare {np.nanpercentile(bG[:,3],[10,50,90]).round(1).tolist()}; no sheet found on {(aG[:,0]<.5).mean():.2f} of ink, {(bG[:,0]<.5).mean():.2f} of bare')
    for t,c in [('face under 9',lambda g:g[...,1]<9),('face 9 to 10.5',lambda g:(g[...,1]>=9)&(g[...,1]<10.5)),('face 10.5 to 12.5',lambda g:(g[...,1]>=10.5)&(g[...,1]<12.5)),('face over 12.5',lambda g:g[...,1]>=12.5),('sheet thinner than 7',lambda g:g[...,3]<7),('7 to 11 thick',lambda g:(g[...,3]>=7)&(g[...,3]<11)),('over 11 thick',lambda g:g[...,3]>=11)]:
        R=[];M=[];w=[];na=0;nb=0
        for (zx,zy),(x,y,g,ok,a,b,f) in zip(Z,D):
            k=c(np.nan_to_num(g)); a_,b_,f_=a&k,b&k,f&k; na+=a_.sum(); nb+=b_.sum()
            if f_.sum()>4: M.append((zy-zx)[f_].mean(0))
            if a_.sum()>=4 and b_.sum()>=20: R.append(zx[a_].mean(0)-zx[b_].mean(0)); w.append(a_.sum()**.5)
        if len(R)<4: print(f'  {t:22s} ink {na}, bare {nb}: too few'); continue
        r=np.average(R,axis=0,weights=w); m=np.mean(M,0); print(f'  {t:22s} share of ink {na/len(aG):.2f}, of bare {nb/sum(d[5].sum() for d in D):.2f} | REAL grey {s(r[:6])} w6 {s(r[12:18])} w24 {s(r[24:30])} like12 {s(r[36:42])} | MADE grey {s(m[:6])} w6 {s(m[12:18])} w24 {s(m[24:30])} like12 {s(m[36:42])}')
