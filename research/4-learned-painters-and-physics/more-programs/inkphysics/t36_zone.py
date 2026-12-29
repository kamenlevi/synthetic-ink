"""Where in the roll does the machine fail? Place (radius from the turning axis, azimuth, height) of the 28 patches from the public mesh, against the coarse scan's contrast over the predicted one."""
import sys,os,json,re,io; sys.path.insert(0,'code'); import numpy as np,pub,mach as M,urllib.request; import tifffile
S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(M.pf(l))]; CA='TMP'; D=[]
for l in S: z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); D.append((l,z['C'].astype(np.float32),z['B'],M.normal(z['B'],z['C'].astype(np.float32))))
MS={}
def mesh(seg):
    if seg in MS: return MS[seg]
    s=pub.segs()[seg]; p=f'PHerc0139/segments/{s}/mesh/{seg}-on-PLACE-9.362um-t2.tifxyz'; u=f'https://{pub.HOST}/?list-type=2&prefix={p}/&max-keys=20'; ks=re.findall(r'<Key>(.*?)</Key>',urllib.request.urlopen(u,timeout=60).read().decode()); MS[seg]=np.stack([tifffile.imread(io.BytesIO(pub.web([k for k in ks if k.endswith(f'/{c}.tif')][0]))) for c in 'xyz'],-1); return MS[seg]
good=[i for i,d in enumerate(D) if int(d[0][2])+int(d[0][4])<5300]; R=[]
for i,(l,C,B,N) in enumerate(D):
    a=M.solve([D[j][3] for j in good if j!=i],1e-8); P=M.predict(B,a); c,p=M.inner(C),M.inner(P); g=float(((c-c.mean())*(p-p.mean())).sum()/((p-p.mean())**2).sum()); r=float(np.corrcoef(c.ravel(),p.ravel())[0,1]); X=mesh(l[0]); y,x=int(l[1])+int(l[3])+64,int(l[2])+int(l[4])+64; q=X[min(int(y/20),X.shape[0]-1),min(int(x/20),X.shape[1]-1)]; rad=np.hypot(q[0]-3310,q[1]-3310); az=np.degrees(np.arctan2(q[1]-3310,q[0]-3310)); R.append((g,r,rad,az,q[2],x,l[0]))
R.sort(key=lambda t:t[0]); print('contrast real/predicted, likeness, radius px, azimuth, height z, canvas x, piece'); [print(f'{t[0]:.2f} {t[1]:.3f} r {t[2]:5.0f} az {t[3]:6.0f} z {t[4]:6.0f} x {t[5]:5d} {t[6]}') for t in R]; print(pub.flush())
