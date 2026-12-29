"""spread24.py : HOW MUCH DO REAL STROKES DIFFER FROM ONE ANOTHER? No net. the test page held my ink to the MEAN of real ink's marks over 132 pieces; the best net's voice comes from single strokes (loud24.py). Here the same pieces (open windows of 0139, at most 12 a winding), piece by piece: real ink against bare papyrus of the same window, by the marks and by three finer numbers (strength of waves to 20 um and of 20 to 45 um, the calmest tenth of the places). What is chance: each of the four bare outlines against the other three. True spread = sqrt(spread of ink - spread of chance). -> out/SPREAD24.json"""
import sys,json,os,time; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,choose10 as C0,patch as P; from scipy import ndimage as ndi,stats
H=F.H; gs=ndi.gaussian_filter; say=F.say; u0=int(np.flatnonzero(F.U==0)[0]); f4=np.float32; KEYS=('bright','strength','lost','lines','calm','fine20','fine45','mid90','calm10'); t=time.time()
def finer(p,i):
    """p: fine part of the levelled stack; i: px that count -> strength (log rms) in three bands of waves and at the calmest tenth of the places, planes 0 to 3 under the face"""
    q=p[u0:u0+4].astype(f4); hp=lambda a,b:gs(q,(0,a,a))-gs(q,(0,b,b)); w=gs(i.astype(f4),5.); lr=np.sqrt(gs(np.where(i[None],hp(0,3.)**2,0),(0,5,5)).mean(0)/np.maximum(w,.2)); g=lambda x:float(np.log(np.sqrt((x[:,i]**2).mean()))); return [g(hp(0,1.2)),g(hp(1.2,2.4)),g(hp(2.4,4.8)),float(np.log(np.percentile(lr[i&(w>.5)],10)))]
def one(s,f,s0,f0): m=C0.marks(s,s0); return [m[k] for k in KEYS[:5]]+[a-b for a,b in zip(f,f0)]
if __name__=='__main__':
    W,v=F.windows(); r=np.random.default_rng(21); by={}; R=[];N=[];ws=[];ids=[]
    for i in r.permutation(len(W)):
        q=W[i]; w=F.WD.get(q[0])
        if w is None or by.get(w,0)>=12: continue
        L=np.asarray(P.label(q[5],q[6])); J1=L==1; b_,y,x=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512)))
        if b_<.05: continue
        V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; hole=V.min(0)==0; _,g,p,s,_=F.flat(V); far=ndi.distance_transform_edt(~J1)[y:y+512,x:x+512]>=8; J=l==1; E=F.er(J)&~hole; mi=E&g
        if E.sum()<4000 or mi.sum()<1000: continue
        B=[]
        for sft in ((128,0),(0,128),(256,128),(128,256)):
            m0=np.roll(E,sft,(0,1))&(l==0)&far&~hole; m=m0&g
            if m0.sum()>2000 and m.sum()>=.8*m0.sum(): a=C0.sums(F.step(p,np.roll(J,sft,(0,1)),m),s,m); B.append((a/a[0],finer(F.step(p,np.roll(J,sft,(0,1)),m),m),int(m.sum())))
        if len(B)<2: continue
        mean=lambda bs:(np.mean([b[0] for b in bs],0),np.mean([b[1] for b in bs],0)); a=C0.sums(F.step(p,J,mi),s,mi); s0,f0=mean(B); R.append(one(a/a[0],finer(F.step(p,J,mi),mi),s0,f0)); ws.append(int(w)); by[w]=by.get(w,0)+1; ids.append((q[5],int(q[6]),int(mi.sum())))
        for k in range(len(B)): s1,f1=mean(B[:k]+B[k+1:]); N.append(one(B[k][0],B[k][1],s1,f1))
        if len(R)%20==0: say(f'{len(R)} pieces  {time.time()-t:.0f}s')
    R,N=np.array(R),np.array(N); say(f'{len(R)} pieces of real ink, {len(set(ws))} windings; {len(N)} bare outlines against the others  {time.time()-t:.0f}s'); rb=lambda x:float(1.4826*np.median(np.abs(x-np.median(x))))
    for k,n in enumerate(KEYS): a,b=R[:,k],N[:,k]; tr=np.sqrt(max(a.var()-b.var(),0)); say(f'  {n:9s} mean {a.mean():+.3f} (chance {b.mean():+.3f});  spread {a.std():.3f}, by chance {b.std():.3f}, TRUE {tr:.3f};  tenths 10/50/90 {np.percentile(a,10):+.2f} {np.percentile(a,50):+.2f} {np.percentile(a,90):+.2f}  (chance {np.percentile(b,10):+.2f} {np.percentile(b,50):+.2f} {np.percentile(b,90):+.2f});  skew {stats.skew(a):+.2f} (chance {stats.skew(b):+.2f})')
    c=np.corrcoef(R.T); say('go together, real pieces: '+', '.join(f'{KEYS[a]} and {KEYS[b]} {c[a,b]:+.2f}' for a,b in ((0,1),(0,5),(0,6),(0,8),(2,6),(6,8),(5,6)))); json.dump(dict(keys=KEYS,real=R.tolist(),bare=N.tolist(),windings=ws,ids=ids),open('out/SPREAD24.json','w'))
