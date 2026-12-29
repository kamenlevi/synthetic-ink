""""""
import sys,numpy as np,cv2
B='DISK/Prizes/SAMEINK/'; out,seed=sys.argv[1],int(sys.argv[2]); r=np.random.default_rng(seed); bank=np.load(B+'BANK_CLEAN/D.npz')['bank']; A={}; M=[]; T={k:[] for k in ('real','ours','prep')}; order=('real','ours','paste','prep','none')
for q in ('0139','0009B'):
    z=np.load(f'{B}s3-{q}.npz'); o=np.load(f'{B}s3-{q}_out.npy'); n=len(z['mask']); ok=[i for i in range(n) if bank[z['info'][i,0]]!='banned' and .1<z['mask'][i][16:112,16:112].mean()<.5]
    for i in ok:
        M.append(z['mask'][i][16:112,16:112])
        for k in T: T[k].append(o[order.index(k)*n+i])
M=np.stack(M); T={k:np.stack(v) for k,v in T.items()}; lo,hi=np.percentile(T['real'][~M],20),np.percentile(T['real'][M],80); print('places',len(M),'range',round(float(lo),2),round(float(hi),2),{k:(round(float(v[M].mean()),2),round(float(v[~M].mean()),2)) for k,v in T.items()})
p=np.sort(r.permutation(len(M))[:6]); rows=[('Where the ink is',[(M[i]*200+35).astype(np.uint8) for i in p])]+[(t,[(np.clip((T[k][i]-lo)/(hi-lo),0,1)*225+15).astype(np.uint8) for i in p]) for t,k in (('What the best model sees: real ink','real'),('What it sees: our new strokes','ours'),('Same papyrus, no ink','prep'))]
S,G,H=216,14,58; W=6*S+7*G; im=np.full((4*(S+H)+G,W),24,np.uint8)
for a,(t,X) in enumerate(rows):
    y=a*(S+H); cv2.putText(im,t,(G,y+41),cv2.FONT_HERSHEY_SIMPLEX,1.05,240,2,cv2.LINE_AA)
    for j,q in enumerate(X): im[y+H:y+H+S,G+j*(S+G):G+j*(S+G)+S]=cv2.resize(q,(S,S),interpolation=cv2.INTER_CUBIC)
cv2.imwrite(out,im); print(im.shape,p)
