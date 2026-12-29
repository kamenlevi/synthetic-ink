"""lab ink139 reg0500.py fetch|go : 0500P2, picture against picture, as regpic.py did for 0139. RUNS ONLY AFTER the checker's WORD (file EXT_2_WORD_0500P2.txt must hold it). The 2.215 um surface volume (level 3) laid on the 9.362 um window by 'same relative place' (what a resize of the label does, px index 0) and moved until the papyrus texture matches best. Middle 512 px of the window. No ink, no label, no reader.
Expected, filed before any picture: 7.63 minus the local rest of the second registration (r2 - r1) under each block. Controls: a planted move (3, -5) comes back; the picture turned by 180 degrees finds nothing; the layer order turned round."""
import sys,json,os,io,numpy as np,cv2,tifffile; sys.path.insert(0,'LABS/ink139/code'); from regpic import *; from s3 import get
from concurrent.futures import ThreadPoolExecutor as TP
H='LABS/ink139/'; NM=[l.strip() for l in open(H+'out/WIN_0500P2.txt') if l.strip()]; os.path.exists(H+'EXT_2_WORD_0500P2.txt') or sys.exit('no word of the checker on file')
SG={s['seg']:s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['split']=='TRAIN'}; V9,V2='9.362um-1.2m-113keV-volume-PLACE','2.215um-0.4m-111keV-volume-PLACE'
def shapes(s): b=f"PHerc0500P2/segments/{SG[s]['long']}/surface-volumes/"; z=json.loads(get(b+V2+'.zarr/3/.zarray')); return b,json.loads(get(b+V9+'.zarr/0/.zarray'))['shape'][1:],json.loads(get(b+V2+'.zarr/0/.zarray'))['shape'],z
def fetch(n):
    w=W[n]; b,(H9,W9),(D1,H1,W1),z=shapes(w['seg']); y0,x0=w['y0']+256,w['x0']+256; box=[max(0,int(y0*H1/H9/8)-6),min(z['shape'][1],int((y0+512)*H1/H9/8)+7),max(0,int(x0*W1/W9/8)-6),min(z['shape'][2],int((x0+512)*W1/W9/8)+7)]; c=z['chunks']; J_=[(i,j) for i in range(box[0]//c[1],(box[1]-1)//c[1]+1) for j in range(box[2]//c[2],(box[3]-1)//c[2]+1)]; A=np.zeros((D1,box[1]-box[0],box[3]-box[2]),np.uint8); nb=0
    def one(ij):
        try: return ij,np.frombuffer(get(b+V2+f'.zarr/3/0/{ij[0]}/{ij[1]}'),np.uint8).reshape(c)
        except Exception as e: return ij,None
    with TP(8) as ex:
        for (i,j),q in ex.map(one,J_):
            if q is None: continue
            nb+=q.nbytes; ya,xa=i*c[1],j*c[2]; y1,y2,x1,x2=max(ya,box[0]),min(ya+c[1],box[1]),max(xa,box[2]),min(xa+c[2],box[3]); A[:,y1-box[0]:y2-box[0],x1-box[2]:x2-box[2]]=q[:,y1-ya:y2-ya,x1-xa:x2-xa]
    os.makedirs(H+'pub/p2pic',exist_ok=True); np.savez(H+f'pub/p2pic/{n}.npz',A=A,box=box,dims=[H9,W9,D1,H1,W1],y0=y0,x0=x0); print(n,'MB',round(nb/1e6),'box',box,flush=True)
P1,Q2=aff('T_P2_r1.json'),T2('T_P2_r2.json')
def fld(s):
    b=f"PHerc0500P2/segments/{SG[s]['long']}/mesh/{s}-on-PLACE-9.362um.tifxyz/"; M=np.stack([tifffile.imread(io.BytesIO(get(b+a+'.tif'))) for a in 'xyz'],-1).astype(np.float64); ok=(M>0).all(-1); m=M.copy(); m[~ok]=np.nan; gy=np.gradient(m,20.,axis=0); gx=np.gradient(m,20.,axis=1); n=np.cross(gy,gx); n/=np.linalg.norm(n,axis=-1,keepdims=True); g=ok&np.isfinite(n).all(-1)&np.isfinite(gy).all(-1); x=M[g]; y=Q2(inv(P1,x)); D=np.full(M.shape,np.nan); D[g]=np.linalg.solve(np.stack([gy[g],gx[g],n[g]],-1),(y-x)[...,None])[...,0]; return D
def go(w):
    s=W[w]['seg']; z=np.load(H+f'pub/p2pic/{w}.npz'); f1=z['A'].astype(np.float32); box=z['box']; H9,W9,D1,H1,W1=z['dims']; y0,x0=int(z['y0']),int(z['x0']); n=512; v9=rows(f'{FP}/sv_{st[w][0]}.npy')(st[w][1])[:,256:768,256:768].astype(np.float32); yy=((np.arange(n)+y0)*H1/H9-3.5)/8-box[0]; xx=((np.arange(n)+x0)*W1/W9-3.5)/8-box[2]; mx,my=np.meshgrid(xx.astype(np.float32),yy.astype(np.float32)); lay=lambda c: (D1-1)/2+(c-13.5)*9.362/2.215
    def slab(q): k=lay(q); q=np.arange(max(0,int(k-3)),min(D1,int(k+4))); return f1[q].mean(0)
    A={l:bp(v9[l]) for l in (4,6,8,10)}; T={}; ls=(4,6,8,10); mp=lambda q: bp(cv2.remap(slab(q),mx,my,1,borderMode=cv2.BORDER_REPLICATE))
    for dz in range(-3,4):
        for fl in (0,1): T[dz,fl]=np.mean([peak(A[l][2*R:-2*R,2*R:-2*R],mp((27-(l+6) if fl else l+6)+dz)[R:-R,R:-R]) for l in ls],0)
    (dz,fl),b=max(T.items(),key=lambda t:t[1][2]); S=np.mean([mp((27-(l+6) if fl else l+6)+dz) for l in ls],0); F=np.mean([A[l] for l in ls],0); X=F[2*R:-2*R,2*R:-2*R]; al=peak(X,S[R:-R,R:-R]); ctl=peak(X[::-1,::-1],S[R:-R,R:-R]); pt=peak(X,np.roll(S,(3,-5),(0,1))[R:-R,R:-R]); loc=np.array([(y+64,x+64,*peak(F[y:y+128,x:x+128],S[y-R:y+128+R,x-R:x+128+R])) for y in range(48,n-48-127,72) for x in range(48,n-48-127,72)]); g=loc[(loc[:,4]>.4)&(abs(loc[:,2:4]-np.array(al[:2])).max(1)<4)]; D=fld(s); q=lambda y,x: D[min(D.shape[0]-1,int(round((y0+y)/20))),min(D.shape[1]-1,int(round((x0+x)/20)))]; e=7.63-np.array([q(y,x)[:2] for y,x in loc[:,:2]]); e=np.nanmedian(e,0); turned=max(v[2] for k,v in T.items() if k[1]!=fl)
    o=dict(win=w,depth=int(dz),flip=int(fl),got=[al[0],al[1]],ncc=al[2],blocks=len(g),got_blocks=np.median(g[:,2:4],0).tolist() if len(g) else None,expect=e.tolist(),turned=ctl[2],planted=[pt[0]-al[0],pt[1]-al[1]],ncc_other_order=turned); json.dump(o,open(H+f'out/reg0500_{w}.json','w'),default=float); print(w,'depth',dz,'order','turned' if fl else 'same','ncc %.2f (other order %.2f, picture turned %.2f)'%(al[2],turned,ctl[2]),'| label lies down %.2f right %.2f'%al[:2],'blocks',len(g),np.round(o['got_blocks'],2) if len(g) else '','| expected',np.round(e,2),'| planted (3,-5) ->',np.round(o['planted'],2),flush=True)
if __name__=='__main__': [dict(fetch=fetch,go=go)[sys.argv[1]](NM[int(i)]) for i in (sys.argv[2].split(',') if len(sys.argv)>2 else range(len(NM)))]
