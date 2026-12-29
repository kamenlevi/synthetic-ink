"""edge24.py : IS THE BRIGHTNESS DEEP UNDER A STROKE THE INK'S, OR DID THE LABEL MAKERS CHOOSE DENSE PAPYRUS? No net. If it is ink, it ends at the stroke's border; dense papyrus knows nothing of the border. The grey plane by plane (px under the slow face), against the distance to the ink's border (below 0: inside the ink; px of 9.4 um), less the bare papyrus 25 to 45 px away in the same window; the 132 pieces of spread24.py; windings drawn again; the px nobody was sure about lie within 13 px of the ink and count as outside, else there is nothing to see at the border -> out/EDGE24.json"""
import sys,json,os,time; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,patch as P; from scipy import ndimage as ndi
say=F.say; f4=np.float32; US=np.arange(-3,9); B=[-99,-9,-6,-4,-2,0,2,4,6,9,13,18,25,45]; t=time.time(); W,v=F.windows(); r=np.random.default_rng(21); by={}; S=[];ws=[]
for i in r.permutation(len(W)):
    q=W[i]; w=F.WD.get(q[0])
    if w is None or by.get(w,0)>=12: continue
    L=np.asarray(P.label(q[5],q[6])); J1=L==1; b_,y,x=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512)))
    if b_<.05: continue
    V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]).astype(f4); hole=ndi.binary_dilation(V.min(0)==0,iterations=3); fs,g,_,_,_=F.flat(V); E=F.er(L[y:y+512,x:x+512]==1)&~hole
    if E.sum()<4000 or (E&g).sum()<1000: continue
    d=np.where(J1,-(ndi.distance_transform_edt(J1)-.5),ndi.distance_transform_edt(~J1)-.5)[y:y+512,x:x+512]; l=L[y:y+512,x:x+512]; ok=g&~hole; G=F.cubic(V,(fs[None]-US[:,None,None]).astype(f4)); k=np.digitize(d,B)-1; Z=np.full((len(US),len(B)-1,2),0.)
    for b in range(len(B)-1): m=ok&(k==b); Z[:,b,1]=m.sum(); Z[:,b,0]=G[:,m].sum(1)
    if Z[0,-1,1]<1500: continue
    S.append(Z); ws.append(int(w)); by[w]=by.get(w,0)+1
S,ws=np.array(S),np.array(ws); say(f'{len(S)} pieces, {len(set(ws))} windings  {time.time()-t:.0f}s')
def prof(j):
    """every piece against its own far papyrus, then the mean over the pieces weighted by the px a bin holds"""
    z=S[j]; m=z[...,0]/np.maximum(z[...,1],1); m=m-m[:,:,-1:]; w_=np.minimum(z[...,1],3000)*(z[...,1]>=60); return (m*w_).sum(0)/np.maximum(w_.sum(0),1)
M=prof(np.arange(len(S))); u=np.unique(ws); D=np.array([prof(np.concatenate([np.flatnonzero(ws==a) for a in r.choice(u,len(u))])) for _ in range(800)]); lo,hi=np.percentile(D,(2.5,97.5),axis=0)
say('grey above the papyrus 25 to 45 px away; columns: distance to the border in px (inside | outside)'); say('px under face   '+' '.join(f'{a:>4d}..{b:<3d}' if a>-90 else f' <{b:<5d} ' for a,b in zip(B[:-1],B[1:])))
for a,uu in enumerate(US): say(f'   {uu:+3d}          '+' '.join(f'{x:+7.2f} ' for x in M[a])+f'   +- {np.mean((hi-lo)[a,:5])/3.92:.2f} inside, {np.mean((hi-lo)[a,6:11])/3.92:.2f} outside')
for nm,(p,q) in {'outside the face (-3..-1)':(0,3),'skin (0..2)':(3,6),'deep (4..7)':(7,11)}.items(): x=D[:,p:q].mean(1); c=M[p:q].mean(0); step=lambda z:z[...,3]-z[...,6]; say(f'{nm:26s} step across the border (2 to 4 px inside less 2 to 4 px outside): {step(c):+.2f} [{np.percentile(step(x),2.5):+.2f}, {np.percentile(step(x),97.5):+.2f}];  wider, 6 to 9 inside less 6 to 9 outside {c[1]-c[8]:+.2f} [{np.percentile(x[:,1]-x[:,8],2.5):+.2f}, {np.percentile(x[:,1]-x[:,8],97.5):+.2f}]')
json.dump(dict(U=US.tolist(),B=B,mean=M.tolist(),lo=lo.tolist(),hi=hi.tolist()),open('out/EDGE24.json','w'))
