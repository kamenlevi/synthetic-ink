"""form4_pick.py: the net's false friends among 397 bare pieces (big/SCAN4_ANE.npz): blobs of its own answer, smoothed 1.5 px, over a bar; each blob is a 'stroke' the net invents. Prints how many there are at several bars; nothing else is chosen here."""
import numpy as np,collections; from scipy import ndimage as ndi; H='LABS/inkphysics'; p=np.load(f'{H}/big/SCAN4_ANE.npz')['p'].astype('f4'); at=np.load(f'{H}/big/SCAN4_AT.npz')['at']; q=np.clip(p,1e-6,1-1e-6); g=np.log(q/(1-q)); print('answered',np.isfinite(p).all(),'mean log odds on bare papyrus %.2f'%g.mean(),'share of px over 0: %.4f, over -.2: %.4f, over -.5: %.4f'%tuple((g>b).mean() for b in (0,-.2,-.5)))
S=np.stack([ndi.gaussian_filter(a,1.5) for a in g])
for bar in (-.2,-.4,-.6,-.8):
    R=[]
    for i in range(len(g)):
        lb,c=ndi.label(S[i]>bar)
        for k in range(1,c+1):
            s=lb==k; a=int(s.sum())
            if a>=900: R.append((i,a,float(g[i][s].mean())))
    best={}
    for i,a,m in R: best[i]=max(best.get(i,(-9,0)),(m,a))
    print(f'bar {bar}: blobs of 900 px and more {len(R)}, in {len(best)} pieces, {len({int(at[i][1]) for i in best})} windows, by winding',dict(collections.Counter(int(at[i][0]) for i in best)),'means',sorted((round(m,2) for m,a in best.values()),reverse=True)[:24])
