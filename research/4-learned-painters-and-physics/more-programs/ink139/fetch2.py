"""lab ink139 fetch2.py: three bands of rows of the 2.399 and 1.129 um meshes for the 14 pieces of 0139 and the 2 training pieces of 0814 (uncompressed TIFF, byte ranges)."""
import sys,os,json,struct,numpy as np; sys.path.insert(0,'LABS/ink139/code'); from s3 import *; from concurrent.futures import ThreadPoolExecutor as T
P='LABS/ink139/pub/'; D=json.load(open(P+'PIECES.json')); S={s['seg']:s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['split']=='TRAIN'}
V={'PHerc0139':dict(m24='PLACE-2.399um',m1='PLACE-1.129um',m9='PLACE-9.362um'),'PHerc0814':dict(m24='PLACE-2.399um',m1='PLACE-1.129um',m9='PLACE-9.362um')}
Z8=['PLACE','PLACE']; J=[]
for s in list(D)+Z8:
    q=S[s]; b=f"{q['sample']}/segments/{q['long']}/"; os.makedirs(P+s,exist_ok=True)
    if s in Z8:
        J+=[('f',b+f"mesh/{s}-on-{V[q['sample']]['m9']}.tifxyz/{a}.tif",P+f'{s}/m9_{a}.tif') for a in 'xyz']+[('f',q['sv'].rstrip('/')+'/0/.zarray',P+s+'/sv9.json'),('f',b+f"surface-volumes/1.129um-0.22m-59keV-volume-PLACE-L1.zarr/0/.zarray",P+s+'/sv1.json')]
    for m in ('m24','m1'): J+=[('b',b+f"mesh/{s}-on-{V[q['sample']][m]}.tifxyz/{a}.tif",P+f'{s}/{m}_band_{a}.npz') for a in 'xyz']
T8=[k for k,z in ls('PHerc0814/transforms/') if k.endswith('transform.json')]; J+=[('f',k,P+'T0814_'+k.split('/')[2]+'.json') for k in T8 if 'PLACE-to-PLACE' in k or 'PLACE-to' in k]
def go(j):
    k,key,p=j
    if os.path.exists(p): return 0
    try:
        if k=='f': b=get(key); open(p,'wb').write(b); return len(b)
        h=get(key,0,1023); o=struct.unpack('<I',h[4:8])[0]; d=h[o:o+512] if o<512 else get(key,o,o+511); n=struct.unpack('<H',d[:2])[0]; t={}
        for i in range(n): a,ty,c=struct.unpack('<HHI',d[2+12*i:10+12*i]); t[a]=struct.unpack('<H' if ty==3 else '<I',d[10+12*i:12+12*i] if ty==3 else d[10+12*i:14+12*i])[0],c
        w,H,so,c=t[256][0],t[257][0],t[273][0],t[259][0]; assert c==1 and t[273][1]==1,('layout',t); R=[int(H*f) for f in (.25,.5,.75)]; B=np.stack([np.frombuffer(get(key,so+r*w*4,so+(r+24)*w*4-1),'<f4').reshape(24,w) for r in R]); np.savez(p,B=B,R=R,shape=(H,w)); return B.nbytes
    except Exception as e: return p+' '+repr(e)[:200]
R=list(T(16).map(go,J)); print(len(J),round(sum(r for r in R if isinstance(r,int))/1e6,1),'MB',[r for r in R if isinstance(r,str)][:6]); print(T8)
