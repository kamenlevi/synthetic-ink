"""speed.py: how long do 5,000 different strokes take on one core? Times 25 windows with their made-up strokes (drawing outlines, finding the face, ink, adding), 0139, warm."""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,ink,strokes as ST,patch as P,fast
W=json.load(open(P.H+'/out/OPEN_WINDOWS.json')); par=fast.tup(json.load(open(P.H+'/out/INK_0139.json'))); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; idx=json.load(open(P.H+'/out/SPEC2.json'))['_windows'][:25]; n=0; t=0; c=0
for k,i in enumerate(idx):
    r=W[i]; V=np.asarray(v[r[5]][r[6]]); a=time.process_time(); m,ns=ST.lay(V.min(0)>0,np.random.default_rng([9,i]),want=.08*1024*1024); d,M,f=ink.change(V,m,par,seed=i); Q=np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8); b=time.process_time()
    if k: n+=ns; t+=b-a
print(n,'strokes',round(t,1),'core seconds:',round(t/n,3),'s a stroke; 5,000 strokes',round(5000*t/n/60,1),'min of one core')
