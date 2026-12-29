"""cross-sections of the 2.4 um scan through strokes, label bar above (red ink, blue bare); full resolution"""
import sys; sys.path.insert(0,'code'); import json,numpy as np,mach as M,reg as G,patch as P,t13_bands as T,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open('out/FIRST12.json')); ids=[int(a) for a in sys.argv[1].split(',')]; k=sys.argv[2] if len(sys.argv)>2 else 'F2'; fig,ax=plt.subplots(len(ids)*3,1,figsize=(26,4.6*len(ids)*1.6),gridspec_kw={'height_ratios':[1,1,1]*len(ids)})
for i,n in enumerate(ids):
    l=S[n]; d=np.load(M.pf(l)); o=T.load(l); lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; F=d[k].astype(np.float32); sh=o[k+'sh'][:3]; at=d['at']; p,q,mid=P.PX[k]
    run=np.array([((lab[r]==1).mean()>.2)*((lab[r]==0).mean()) for r in range(176)]); rows=[int(v) for v in np.argsort(-run)[:60]]; R=[rows[0]]; [R.append(r) for r in rows if min(abs(r-a) for a in R)>14 and len(R)<3]; R=(R+[60,90,120])[:3]
    x=np.arange(0,176,.25); X=P.c2f(x+at[1]+sh[2],k)-d[k+'at'][1]; z=np.arange(F.shape[0]); 
    for j,r in enumerate(R):
        y=P.c2f(np.array([r-.1,r,r+.1])+at[0]+sh[1],k)-d[k+'at'][0]; im=G.read(F,z,y,X,1).mean(1); b=lab[r][np.clip(np.round(x).astype(int),0,175)]; rgb=np.repeat(np.clip(im/170,0,1)[...,None],3,-1); bar=np.zeros((5,len(x),3)); bar[:,b==1]=(1,.1,.1); bar[:,b==0]=(.1,.3,1); bar[:,b==255]=(.4,.4,.4); ax[3*i+j].imshow(np.concatenate([bar,rgb,bar]),aspect='auto',interpolation='nearest'); ax[3*i+j].set_title(f'{l[0]} row {r} {k}',fontsize=9); ax[3*i+j].axis('off')
plt.tight_layout(); plt.savefig('out/view4.png',dpi=52)
