"""side.py: on which face does the writing lie, window by window? Real ink's mark (development labels) of each window of 0841 and 0009B with 40 or more ink cells: likeness by layer group, and the middle layer of the mark. Pieces with the mark on low layers would carry their writing on the other face."""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]; s=lambda m:' '.join(f'{x:+.2f}' for x in m); mid=np.array([1,4,7,10,12.5,15.])
for n,packs in (('0841',['new0841a']),('0009B',['new0009b','new0009b2'])):
    D=[]
    for pk in packs:
        lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r'); N=json.load(open(f'{A_}/{pk}/names.json'))
        for i in range(len(lab)):
            z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=er(z['n']); I,J=FE.cells(np.asarray(lab[i]))
            if ok.sum()>=200: D.append((N[i]['seg'],i,z['X'],ok,ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)))
    sd=np.sqrt(np.mean([BE.level(x,ok)[ok].var(0) for _,_,x,ok,_,_ in D],0)); P={}
    for sg,i,x,ok,a,b in D:
        if a.sum()<40 or b.sum()<100: continue
        Z=BE.level(x,ok,sd); m=Z[a].mean(0)-Z[b].mean(0); P.setdefault(sg,[]).append((a.sum(),m,i))
    print(f'\nPHerc {n}: {len(P)} pieces'); c=[]
    for sg,L in sorted(P.items(),key=lambda q:-sum(l[0] for l in q[1])):
        w=np.array([l[0] for l in L],float); m=np.average([l[1] for l in L],axis=0,weights=w); k=np.clip(-(m[30:36]+m[36:42]),0,None); cg=(k*mid).sum()/max(k.sum(),1e-6); c.append((cg,w.sum()))
        if len(c)<=22: print(f'  {sg:28.28s} {len(L):3d} windows {int(w.sum()):5d} ink cells | grey {s(m[:6])} | w6 {s(m[12:18])} | like12 {s(m[36:42])} | middle of the mark {cg:.1f}')
    c=np.array(c); print('  middle of the mark over pieces, 10/25/50/75/90 %:',np.percentile(c[:,0],[10,25,50,75,90]).round(1).tolist())
