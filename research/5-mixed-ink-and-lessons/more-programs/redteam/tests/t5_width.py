"""T5: how wide are the painted letters' labels against real Paris 4 letters' labels (training half P4B, EVEN places only)? Labels only; no CT, no reader, no score. Stroke width of a mask = 4 x mean inner distance (a strip of width w reads w)."""
import os; [os.environ.__setitem__(v,'1') for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, json, zipfile, hashlib, numpy as np, cv2; from scipy import ndimage as ndi
cv2.setNumThreads(1); F='LABS/first_painters/'; even=lambda p:int(hashlib.md5((p+'V4FIT').encode()).hexdigest(),16)%2==0
def wid(K): d=cv2.distanceTransform(np.pad(K,1).astype(np.uint8),2,5); return 4*float(d[d>0].mean())-1
def q(a): a=np.array(a); return f'n {len(a)}: mean {a.mean():.2f}, quartiles {np.percentile(a,25):.1f} / {np.median(a):.1f} / {np.percentile(a,75):.1f}'
if sys.argv[1]=='keys':
    for f in sys.argv[2:]:
        z=np.load(f,allow_pickle=False,mmap_mode=None); print(f.split('/')[-1],[(k,z.zip.getinfo(k+'.npy').file_size) for k in z.files])
else:
    d=f'{F}/data/teach/paris4/kits/kit_P4A'; J={w['win']:w for w in json.load(open(d+'/MANIFEST_V5.json'))['windows']}; st=json.load(open(d+'/STORES.json'))['stores']; t=np.load(d+'/t_0.npy',mmap_mode='r'); pb=np.load(d+'/pap_0.npy',mmap_mode='r'); W={'faint':[],'mid':[],'strong':[]}; A={k:[] for k in W}; nw=0
    for n,w in J.items():
        if n not in st or not even(w['comp']): continue
        nw+=1; i=st[n][1]; T=np.asarray(t[i]); P=np.unpackbits(pb[i],axis=-1).astype(bool); ink=T>=128; lab,m=ndi.label(ndi.binary_closing(ink,iterations=3)&ink)
        for j,s in enumerate(ndi.find_objects(lab)):
            K=(lab[s]==j+1)&P[s]
            if K.sum()<338 or K.shape[0]>138 or K.shape[1]>138: continue
            b=('faint','mid','strong')[int(np.digitize(np.median(T[s][lab[s]==j+1]),(208,226)))]; W[b].append(wid(K)); A[b].append(int(K.sum()))
    for b in W: print('REAL P4B even places',b,'| width',q(W[b]),'| area',q(A[b]))
    print('windows',nw)
