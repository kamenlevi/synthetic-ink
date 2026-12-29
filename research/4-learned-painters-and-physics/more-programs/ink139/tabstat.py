"""lab ink139 tabstat.py: what 0139 says for the tables, versions LIE and MOVED -> out/TABSTAT.json. the test page"""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; import read_clear as R; from read_clear import Boot; import glob
H='LABS/ink139'; R.PX='C'; Z=R.load('S'); M=np.load(H+'/big/META.npz'); I=M['i']; sd,bad,place=M['sd'],M['bad'],M['place'].astype(str)
P=[np.load(f) for f in sorted(glob.glob(H+'/out/L_*.npz'))]; o=np.argsort(np.concatenate([p['idx'] for p in P])); mean,fine=(np.concatenate([p[k] for p in P])[o] for k in ('mean','fine')); assert (np.sort(np.concatenate([p['idx'] for p in P]))==np.arange(213)).all()
lr=lambda a,b:.5*np.log(a/b); BO=Boot(place); zb=Z['mean'][I][:,0,0]-Z['mean'][I][:,1,0]; zf=lr(Z['fine'][I][:,0,0],Z['fine'][I][:,1,0]); mb=mean[:,0,0]-mean[:,4,0]; mf=lr(fine[:,0,0],fine[:,4,0])
print('CHECK (a) letters equal lab fine: bright',abs(mean[:,0,0]-Z['mean'][I][:,0,0]).max(),'fine',abs(fine[:,0,0]/Z['fine'][I][:,0,0]-1).max()); h=lambda m,z:[bool(q[1]<=m[:,l].mean()<=q[2]) for l in range(17) for q in [BO(z[:,l])]]
print('CHECK (b) layers inside: bright',sum(h(mb,zb)),'fine',sum(h(mf,zf)),'of 17 | mean bright mine',mb.mean(0).round(1),'lab fine',zb.mean(0).round(1))
sm=lambda v: np.convolve(np.pad(v,1,'edge'),np.array([1,2,1])/4,'valid'); L=np.arange(17); mg=np.zeros((128,128),bool); mg[8:-8,8:-8]=1; E=[-99,-30,-18,-9,-4,0,4,8,12]; B0=Boot(place); out={}
X={v:np.load(f'{H}/big/X_{v}.npy',mmap_mode='r') for v in ('LIE','MOVED')}; N=np.load(H+'/big/X_bare.npy',mmap_mode='r')
for a,v in ((0,'LIE'),(1,'MOVED')):
    b=mean[:,a,0]-mean[:,4,0]; q=np.array([B0(b[:,l]) for l in L]); ok=q[:,1]>0; pk=int(q[:,0].argmax()); lo=hi=pk
    while lo>0 and ok[lo-1]: lo-=1
    while hi<16 and ok[hi+1]: hi+=1
    r=np.full((len(I),8),np.nan)
    for n in range(len(I)):
        x=np.array(X[v][n,4:8]).astype(np.float32).mean(0)-np.array(N[n,0,4:8]).astype(np.float32).mean(0)
        for j in range(8):
            k=(sd[n]>E[j])&(sd[n]<=E[j+1])&mg&~bad[n]
            if k.sum()>=60: r[n,j]=x[k].mean()
    k=np.isfinite(r).all(1); w=np.array([Boot(place[k])(r[k,j]) for j in range(8)]); c=np.maximum(w[:,0],0); c=np.minimum.accumulate(c/c[0]); c[:5]=np.maximum(w[:5,0],0)/w[0,0]
    WX=[-30,-24,-13.5,-6.5,-2,0,2,6,11]; WW=[1.,*c[1:5],(c[4]+c[5])/2,*c[5:7],0.]
    wt=lambda s: np.interp(s,WX,WW); wm=np.mean([wt(s)[core(s)].mean() for s in sd]); T=np.interp(L,(lo-3,lo,hi,hi+2.5),(0,1,1,0)); d=np.maximum(sm(b.mean(0))*T,0)/wm; f=lr(fine[:,a,0],fine[:,4,0]); t=np.maximum(sm(f.mean(0))*np.interp(L,(2,3,8,9.5),(0,1,1,0)),0)
    out[v]=dict(run=[lo,hi],d=d.tolist(),t=t.tolist(),wb_px=WX,wb_w=[round(float(x),3) for x in WW],wm=float(wm),bright=q.tolist(),fine=[list(map(float,B0(f[:,l]))) for l in L],patches=int(k.sum()))
    print(v,'run',lo,hi,'patches with all bins',int(k.sum()),'\n  bins 30+,18-30,9-18,4-9,0-4 | outside 0-4,4-8,8-12:',' | '.join('%+.2f [%.2f, %.2f]'%tuple(x[:3]) for x in w),'\n  curve',np.round(WW,2),'mean in cores',round(wm,3),'\n  d',d.round(2),'\n  t',t.round(3))
v=[B0(x) for x in ((mean[:,1,0]-mean[:,0,0])).T]; print('moved - lie, brightness by layer',' '.join('%d:%+.2f[%.2f,%.2f]'%(l,*x[:3]) for l,x in enumerate(v))); v=[B0(x) for x in lr(fine[:,1,0],fine[:,0,0]).T]; print('moved - lie, FINE by layer',' '.join('%d:%+.3f[%.3f,%.3f]'%(l,*x[:3]) for l,x in enumerate(v)))
json.dump(out,open(H+'/out/TABSTAT.json','w'),indent=1)
