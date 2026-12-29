"""t54_layers.py NMADE: WHERE IS THE MISSING MARK? The coarse scan's 'neighbouring layers less alike' is about flat layers, not about depths under each fibre. So here the fine scan is read on surfaces parallel to the SMOOTH face (290 um Gauss), every 5 um from 15 um outside to 25 um inside, in the coarse scan's waves (56-112 and 112-225 um): likeness of two surfaces 10 um apart, and the pattern's size on each; real ink less bare (27 patches), film B, the full skin on a quarter, and recipe-1-like relief binding for comparison, all less untouched."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,surf as SF; from scipy import ndimage as ndi
CA='TMP'; S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}')]; U=np.arange(-15,26,5.); B=((5,10),(10,20))
def stats(V,sels,mid,face=None):
    top,bot=SF.faces(V,68.,mid) if face is None else face; ok=np.isfinite(top)&(bot<V.shape[0]-14)&(top>6)&(bot-top>8); g=np.where(ok,bot,0); y,x=np.indices(ok.shape); w=lambda A,s:ndi.gaussian_filter(np.where(ok,A,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); gs=w(g,60.); e=ndi.binary_erosion(ok,iterations=2); L=[]
    for u in U: zz=np.clip(gs-u/2.399,0,len(V)-1.001); i=zz.astype(int); L.append(V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))
    H=[[w(a,s1/2.2)-w(a,s2/2.2) for a in L] for s1,s2 in B]; o=[]
    for sel in sels:
        q=sel&e; r=[]
        for h in H: r+=[np.corrcoef(h[k][q],h[k+2][q])[0,1] for k in range(len(U)-2)]+[np.log(h[k][q].std()) for k in range(len(U))]
        r+=[np.log((w(g,s1/2.2)-w(g,s2/2.2))[q].std()) for s1,s2 in B]+[a[q].mean() for a in L]; o.append(r)
    return np.array(o)
R=[];O=[];t=time.time()
for l in S:
    z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); V=z['V'].astype(np.float32)/2; i,b=z['lab']==1,z['lab']==0
    if i.sum()<4000 or b.sum()<8000: continue
    r=stats(V,(i,b),0,(z['top'],z['bot'])); R.append(r[0]-r[1]); q=stats(V[::-1],(i,b),0,(len(V)-1-z['bot'],len(V)-1-z['top'])); O.append(q[0]-q[1])
R,O=np.array(R),np.array(O); MD={'film B':json.load(open('out/INK_FILM_B.json')),'full skin .25':dict(share=.25)}; Q={k:[] for k in MD}
for l in S[:int(sys.argv[1])]:
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); F=d['F2']; h,w_=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w_]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w_]; sel=z['lab']==0; mask=np.kron(sel,np.ones((2,2)))[:h,:w_]; mid=54.-z['sh'][0]*9.362/2.399; b0=SF.binned(F.astype(np.float32)); s0=stats(b0,(sel,),mid)[0]; RHO=FI.matter2(F)[0]
    for k,p in MD.items(): D,_=FI.change(F,bot,mask,p,1,RHO); Q[k].append(stats(b0+SF.binned(FI.to_fine(D)),(sel,),mid)[0]-s0)
e=lambda a:a.std(0)/len(a)**.5; n=len(U)
def row(nm,a,s,err=None): print(f'{nm:16s}',' '.join(f'{v:+.3f}' for v in a[s])); (print(f'{"  +-":16s}',' '.join(f' {v:.3f}' for v in err[s])) if err is not None else 0)
for b,(nm,o) in enumerate((('56-112 um',0),('112-225 um',2*n-2))):
    print(f'\nWAVES {nm}: likeness of surfaces 10 um apart, upper one at',[int(v) for v in U[:-2]],'um below the smooth face'); s=slice(o,o+n-2); row('REAL',R.mean(0),s,e(R)); row('other face',O.mean(0),s,e(O)); [row(k,np.mean(q,0),s) for k,q in Q.items()]
    print('  size of the pattern (log) at',[int(v) for v in U]); s=slice(o+n-2,o+2*n-2); row('REAL',R.mean(0),s,e(R)); row('other face',O.mean(0),s,e(O)); [row(k,np.mean(q,0),s) for k,q in Q.items()]
s=slice(4*n-4,4*n-2); print('\nrelief of the face (log), 56-112 and 112-225 um'); row('REAL',R.mean(0),s,e(R)); row('other face',O.mean(0),s,e(O)); [row(k,np.mean(q,0),s) for k,q in Q.items()]
s=slice(4*n-2,5*n-2); print('\nmean grey at',[int(v) for v in U]); row('REAL',R.mean(0),s,e(R)); row('other face',O.mean(0),s,e(O)); [row(k,np.mean(q,0),s) for k,q in Q.items()]
