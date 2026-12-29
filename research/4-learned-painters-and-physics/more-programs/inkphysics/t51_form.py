"""t51_form.py NMADE: THE FORM of ink's pattern, not its strength (the strong net reads waves of 6 to 20 coarse px inside the face). Fine scan, skin 3-8 um under the written face: skewness and tail weight of the grey in three wave bands (28-56, 56-112, 112-225 um), how the pattern goes with the height of the face (ink in hollows or on ridges), and how alike the skin is 3 um and 9 um deep; real ink less bare, and made ink less untouched (film A; full skin on a quarter in spots)."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,surf as SF; from scipy import ndimage as ndi
CA='TMP'; S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}')]; B=((2.5,5),(5,10),(10,20))
def stats(V,sels,mid,face=None):
    top,bot=SF.faces(V,68.,mid) if face is None else face; ok=np.isfinite(top)&(bot<V.shape[0]-14)&(top>6)&(bot-top>8); g=np.where(ok,bot,0); y,x=np.indices(ok.shape); w=lambda A,s:ndi.gaussian_filter(np.where(ok,A,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3)
    sl=lambda u:(lambda zz,i:V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))(np.clip(g-u/2.399,0,len(V)-1.001),np.clip(g-u/2.399,0,len(V)-1.001).astype(int)); a3,a5,a9,a18=sl(3.),sl(5.5),sl(9.),sl(18.); K=(a3+a5+sl(8.))/3; o=[]; e=ndi.binary_erosion(ok,iterations=2); hz=lambda A,s1,s2:w(A,s1/2.2)-w(A,s2/2.2)
    for sel in sels:
        q=sel&e; r=[]
        for s1,s2 in B: p=hz(K,s1,s2)[q]; p=p-p.mean(); r+=[(p**3).mean()/(p**2).mean()**1.5,np.log((p**2).mean())/2]
        for s1,s2 in B: p,h=hz(K,s1,s2)[q],hz(g,s1,s2)[q]; r+=[np.corrcoef(p,h)[0,1]]
        for s1,s2 in B: r+=[np.corrcoef(hz(a3,s1,s2)[q],hz(a9,s1,s2)[q])[0,1]]
        for s1,s2 in B: r+=[np.corrcoef(hz(a9,s1,s2)[q],hz(a18,s1,s2)[q])[0,1]]
        o.append(r)
    return np.array(o)
N=[f'{a} {b}' for b in ('28-56','56-112','112-225') for a in ('skew','size(log)')]+[f'with height {b}' for b in ('28-56','56-112','112-225')]+[f'like 3/9 um {b}' for b in ('28-56','56-112','112-225')]+[f'like 9/18 um {b}' for b in ('28-56','56-112','112-225')]
if __name__=='__main__':
    R=[];O=[];t=time.time()
    for l in S:
        z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); V=z['V'].astype(np.float32)/2; i,b=z['lab']==1,z['lab']==0
        if i.sum()<4000 or b.sum()<8000: continue
        r=stats(V,(i,b),0,(z['top'],z['bot'])); R.append(r[0]-r[1]); q=stats(V[::-1],(i,b),0,(len(V)-1-z['bot'],len(V)-1-z['top'])); O.append(q[0]-q[1])
    R,O=np.array(R),np.array(O); MD={'film A':dict(share=.17,vary=1.44,slen=90.,thick=-2.,coat=-5.,hide=12.,tex=13.),'full skin on .25':dict(share=.25)}; Q={k:[] for k in MD}
    for l in S[:int(sys.argv[1])]:
        d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); F=d['F2']; h,w_=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w_]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w_]; sel=z['lab']==0; mask=np.kron(sel,np.ones((2,2)))[:h,:w_]; mid=54.-z['sh'][0]*9.362/2.399; b0=SF.binned(F.astype(np.float32)); s0=stats(b0,(sel,),mid)[0]; RHO=FI.matter2(F)[0]
        for k,p in MD.items(): D,_=FI.change(F,bot,mask,p,1,RHO); Q[k].append(stats(b0+SF.binned(FI.to_fine(D)),(sel,),mid)[0]-s0)
        print(l[0],f'{time.time()-t:.0f}s',file=sys.stderr,flush=True)
    print('%-24s %-18s %-18s'%('ink less bare','REAL, written face','other face')+' '.join('%-18s'%k for k in Q)); e=lambda a:a.std(0)/len(a)**.5
    for k,n in enumerate(N): print('%-24s %+.3f +-%.3f     %+.3f +-%.3f     '%(n,R[:,k].mean(),e(R)[k],O[:,k].mean(),e(O)[k])+'     '.join('%+.3f +-%.3f'%(np.array(q)[:,k].mean(),e(np.array(q))[k]) for q in Q.values()))
