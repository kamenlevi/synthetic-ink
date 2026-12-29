"""lab ink139 fetch3.py: the 1.129 um surface volume (level 3, 18 um) under the middle 512 px of one passed training window per piece of 0139. Public, uncompressed chunks."""
import sys,os,json,numpy as np; sys.path.insert(0,'LABS/ink139/code'); from s3 import *; from concurrent.futures import ThreadPoolExecutor as T; import urllib.error
P='LABS/ink139/pub/'; D=json.load(open(P+'PIECES.json')); L=[l.split('\t')[0] for l in open('LABS/checks/work/ext2b/LIST_764.tsv')][1:]
W={w['win']:w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; pick={}
for w in sorted(L):
    if W[w]['seg'] in D and w.startswith('a8'): pick.setdefault(W[w]['seg'],w)
for w in sorted(L):
    if W[w]['seg'] in D: pick.setdefault(W[w]['seg'],w)
J=[]; I={}
for s,w in pick.items():
    b=f"PHerc0139/segments/{D[s]}/surface-volumes/1.129um-0.22m-59keV-volume-PLACE-L1.zarr/"; z=json.loads(get(b+'3/.zarray')); H1,W1=json.load(open(P+s+'/sv1.json'))['shape'][1:]; H9,W9=json.load(open(P+s+'/sv9.json'))['shape'][1:]; y0,x0=W[w]['y0']+256,W[w]['x0']+256
    a=[int((y0+8)*H1/H9/8)-6,int((y0+520)*H1/H9/8)+7,int((x0+8)*W1/W9/8)-6,int((x0+520)*W1/W9/8)+7]; I[s]=dict(win=w,y0=y0,x0=x0,box=a,z=z['shape'],ch=z['chunks']); c=z['chunks']; J+=[(s,b+f"3/0{z.get('dimension_separator','.')}{i}{z.get('dimension_separator','.')}{j}",i,j) for i in range(a[0]//c[1],(a[1]-1)//c[1]+1) for j in range(a[2]//c[2],(a[3]-1)//c[2]+1)]
print(len(J),'chunks',{tuple(v['ch']) for v in I.values()},{v['z'][0] for v in I.values()},flush=True)
def g(j):
    try: return j,get(j[1])
    except urllib.error.HTTPError as e: return j,None
A={s:np.zeros((v['z'][0],v['box'][1]-v['box'][0],v['box'][3]-v['box'][2]),np.uint8) for s,v in I.items()}; n=0
for (s,k,i,j),b in T(24).map(g,J):
    if b is None: continue
    n+=len(b); v=I[s]; c=v['ch']; B=np.frombuffer(b,np.uint8).reshape(c); y,x=i*c[1]-v['box'][0],j*c[2]-v['box'][2]; a=A[s]; y1,x1=max(0,y),max(0,x); y2,x2=min(a.shape[1],y+c[1]),min(a.shape[2],x+c[2]); a[:,y1:y2,x1:x2]=B[:a.shape[0],y1-y:y2-y,x1-x:x2-x]
np.savez(P+'SV1_L3.npz',**A); json.dump(I,open(P+'SV1_L3.json','w'),indent=1); print(n/1e6,'MB')
