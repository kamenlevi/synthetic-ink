"""depth24.py real | made : HOW DEEP DOES REAL INK REACH IN THE COARSE SCAN? No net. The marks plane by plane, one px (9.4 um) apart, counted from the face:
 bright  slow part of the grey, inside the ink less bare papyrus     strength  log rms of the fine part     lost  share of the fibre lines' own excess that is gone (as in choose10.marks, but one plane at a time)
 alike   likeness of this plane's fine part with the next one's (made or inked less bare)
real  the 132 pieces of spread24.py (open windows of 0139, real ink against bare papyrus of the same window through the same outlines), ranges: windings drawn again -> out/DEPTH24_real.json
made  the crops of the test page (20 fresh windows: my plates, no matter, torn, made even, cracknet120, film B against the same place untouched) and of the test page (real skins and strange bare skins moved onto bare hosts) -> out/DEPTH24_made.json"""
import sys,json,os,time; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,choose10 as C0,patch as P; from scipy import ndimage as ndi
H=F.H; gs=ndi.gaussian_filter; say=F.say; f4=np.float32; US=np.arange(-2,8); a0=[int(np.flatnonzero(F.U==u)[0]) for u in US]; t=time.time()
def sums(p,s,i):
    """[planes, 7]: px, slow grey, fine part squared, stripes across and along (waves of .9 to 2.7 px), fine part times the next plane's, next plane's squared"""
    O=[]
    for k in a0:
        q=p[k].astype(f4); b=gs(q,.9)-gs(q,2.7); gy,gx=np.gradient(b); n=p[k+1].astype(f4); O.append([i.sum(),s[k][i].sum(),(q[i]**2).sum(),(gy**2)[i].sum(),(gx**2)[i].sum(),(q[i]*n[i]).sum(),(n[i]**2).sum()])
    return np.array(O,float)
def marks(A,B):
    """A: inked or made, B: bare; [planes, 7] each, per px"""
    st=lambda a:(a[:,3]-a[:,4])/(a[:,3]+a[:,4]); al=lambda a:a[:,5]/np.sqrt(a[:,2]*a[:,6]); ex=lambda a:(a[:,3]-a[:,4]); return dict(bright=A[:,1]-B[:,1],strength=.5*np.log(A[:,2]/B[:,2]),lost=1-st(A)/st(B),lines=1-ex(A)/ex(B),alike=al(A)-al(B),own=st(B))
def show(n,M,R=None):
    for k in ('bright','strength','lost','lines','alike'): say(f'  {n if k=="bright" else "":22s} {k:9s} '+' '.join(f'{v:+6.2f}' for v in M[k])+('' if R is None else '     range '+' '.join(f'[{a:+.2f},{b:+.2f}]' for a,b in zip(*R[k]))))
def real():
    W,v=F.windows(); r=np.random.default_rng(21); by={}; A=[];B=[];ws=[]
    for i in r.permutation(len(W)):
        q=W[i]; w=F.WD.get(q[0])
        if w is None or by.get(w,0)>=12: continue
        L=np.asarray(P.label(q[5],q[6])); J1=L==1; b_,y,x=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512)))
        if b_<.05: continue
        V=np.asarray(v[q[5]][q[6]][:,y:y+512,x:x+512]); l=L[y:y+512,x:x+512]; hole=V.min(0)==0; _,g,p,s,_=F.flat(V); far=ndi.distance_transform_edt(~J1)[y:y+512,x:x+512]>=8; J=l==1; E=F.er(J)&~hole; mi=E&g
        if E.sum()<4000 or mi.sum()<1000: continue
        b=[]
        for sft in ((128,0),(0,128),(256,128),(128,256)):
            m0=np.roll(E,sft,(0,1))&(l==0)&far&~hole; m=m0&g
            if m0.sum()>2000 and m.sum()>=.8*m0.sum(): z=sums(F.step(p,np.roll(J,sft,(0,1)),m),s,m); b.append(z/z[:,:1])
        if len(b)<2: continue
        a=sums(F.step(p,J,mi),s,mi); A.append(a/a[:,:1]); B.append(np.mean(b,0)); ws.append(int(w)); by[w]=by.get(w,0)+1
    A,B,ws=np.array(A),np.array(B),np.array(ws); M=marks(A.mean(0),B.mean(0)); u=np.unique(ws); d=[marks(A[j].mean(0),B[j].mean(0)) for j in (np.concatenate([np.flatnonzero(ws==a) for a in r.choice(u,len(u))]) for _ in range(1000))]; R={k:np.percentile([q[k] for q in d],(2.5,97.5),axis=0) for k in M}; say(f'REAL INK, {len(A)} pieces, {len(u)} windings; px under the face: '+' '.join(f'{x:+d}' for x in US)+f'  {time.time()-t:.0f}s'); show('real ink',M,R); say('  bare papyrus, own lines '+' '.join(f'{x:+.2f}' for x in M['own'])); json.dump(dict(U=US.tolist(),marks={k:M[k].tolist() for k in M},range={k:R[k].tolist() for k in R}),open('out/DEPTH24_real.json','w'))
def made():
    Ms,_,_=C0.outlines(); O={}
    def add(key,V,U_,J):
        full=lambda q:np.pad(q,((0,1),(0,0),(0,0)),mode='edge'); f1=F.flat(full(V)); f0=F.flat(full(U_)); i=F.er(J)&f1[1]&f0[1]; i[:16]=i[-16:]=0; i[:,:16]=i[:,-16:]=0
        if i.sum()<300: return
        a,b=(sums(F.step(q[2],J,i),q[3],i) for q in (f1,f0)); O.setdefault(key,[]).append((a/a[:,:1],b/b[:,:1]))
    k=np.load(f'{H}/big/S21_AT.npz')['k']; v=np.load(f'{H}/big/S21_PACK.npz')['v']; NM={0:'MY PLATES',6:'no matter added',14:'torn out',9:'cracknet120',1:'film B',15:'made even'}
    for x in np.flatnonzero(k[:,3]==-1):
        for y in np.flatnonzero((k[:,0]==k[x,0])&np.isin(k[:,3],list(NM))): add(NM[int(k[y,3])],v[y],v[x],Ms[k[x,2]][16:144,16:144])
    z=np.load(f'{H}/big/SKIN22_AT.npz'); k,Mk=z['k'],z['m']; v=np.load(f'{H}/big/SKIN22_PACK.npz')['v']; at=lambda n,a:np.flatnonzero((k[:,0]==n)&(k[:,1]==a))[0]
    for n in np.unique(k[:,0]):
        for h in (0,1): [add(t_,v[at(n,a+h)],v[at(n,20+h)],Mk[n][16:144,16:144]) for a,t_ in ((22,'real skin, moved'),(28,'strange skin, moved'))]
    say(f'MADE, against the same place untouched; px under the face: '+' '.join(f'{x:+d}' for x in US)+f'  {time.time()-t:.0f}s'); G={}
    for q,z_ in O.items(): a,b=(np.mean([c[j] for c in z_],0) for j in (0,1)); M=marks(a,b); show(f'{q} ({len(z_)})',M); G[q]={c:M[c].tolist() for c in M}
    json.dump(dict(U=US.tolist(),made=G),open('out/DEPTH24_made.json','w'))
if __name__=='__main__': dict(real=real,made=made)[sys.argv[1]]()
