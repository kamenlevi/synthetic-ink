"""form4_friends.py: bare places of PHerc 0139 the winner's FINAL net takes for ink (lab faint's stored answers, windings it was never taught, open windows): spots of 900 px or more with log odds over -.2, on papyrus labelled bare, 8 px off any ink. Only counts and places are printed."""
import sys; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,json,patch as P,collections; from scipy import ndimage as ndi
H=P.H; WD=json.load(open(f'{H}/out/WIND.json')); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); key={('y139'+w[5],int(w[6])):i for i,w in enumerate(O)}; T='DISK/Prizes/faint/'; R=[]; n=collections.Counter()
for a,m in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    z=np.load(T+m+'.npz'); pk='y139'+str(z['pack'])[-1]; Q=np.load(T+a+'.npz')['p']; Q=Q[:322] if m=='r3_y139b_m' else Q[322:] if m=='r3_y139c_m' else Q
    for i in range(len(z['w'])):
        k=key.get((pk,int(z['w'][i])))
        if k is None or WD.get(O[k][0]) not in {23,34,47,51,53}: continue
        n['crops']+=1; p=np.clip(Q[i].astype('f4'),1e-5,1-1e-5); g=ndi.gaussian_filter(np.log(p/(1-p)),1.5); y0,x0=int(z['y'][i])+16,int(z['x'][i])+16; L=np.asarray(P.label(O[k][5],O[k][6])); far=ndi.distance_transform_edt(L[max(y0-40,0):y0+136,max(x0-40,0):x0+136]!=1)[min(y0,40):,min(x0,40):][:96,:96]; l=L[y0:y0+96,x0:x0+96]
        if l.shape!=(96,96): continue
        lb,c=ndi.label(g>-.2)
        for q in range(1,c+1):
            s=lb==q; ar=int(s.sum())
            if ar<900: continue
            n['loud spots']+=1; bare=float((l[s]==0).mean()); d=float(far[s].min())
            if bare>.98 and d>=8: cy,cx=(int(v.mean()) for v in np.nonzero(s)); R.append((WD[O[k][0]],k,y0-32,x0-32,ar,round(float(g[s].mean()),2),i,m))
print(dict(n),'false friends',len(R),'by winding',dict(collections.Counter(r[0] for r in R)),'windows',len({r[1] for r in R})); [print(r) for r in sorted(R,key=lambda r:-r[5])[:40]]
