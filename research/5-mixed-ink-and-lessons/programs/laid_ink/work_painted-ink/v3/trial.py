"""trial.py TAG ROLL PART PER [SEED] : windows of the new recipe, laid by the package's own newshape.py. PART teach = tuning; PART kept = the 105 places of the page (stroke, place and second place as in v2 s3). Order real, ours, paste, prep, none -> sameink/run/pub-TAG-ROLL_win.npy"""
import sys,os,time;H='LABS/PUBLISH_DEC/work_painted-ink/';sys.path.insert(0,os.environ.get('PKG',H+'v3/pkg'));import numpy as np,cv2;cv2.setNumThreads(1)
from painted_ink import newshape as N,realink as R
tag,roll,part,per=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]);seed=int(sys.argv[5]) if len(sys.argv)>5 else 7;LOT=int(os.environ.get('LOT',{'0139':13,'0009B':25}[roll]));N.CHOICE=int(os.environ.get('CHOICE',N.CHOICE));N.REACH=int(os.environ.get('REACH',N.REACH));t0=time.time();B='DISK/Prizes/OWNINK/BANK7'
Z=np.load(B+'/D.npz');z={k:Z[k] for k in ('bank','roll','win','f','par')};V=np.load(B+'/V.npy',mmap_mode='r');M=np.load(B+'/R.npy',mmap_mode='r');ban=np.load(H+'v2/rerun/BAN.npy');h=np.load(H+'v2/rerun/same/hosts.npz');q=h['roll']==roll;HV,HW=h['V'][q],h['where'][q]
pool=np.flatnonzero((z['bank']==part)&(z['roll']==roll)&~ban);r=np.random.default_rng([seed,int(roll[:4])]);_c={}
def don(i):
    if i not in _c:_c[i]=R.Donor(np.asarray(V[i]),z['f'][i],np.asarray(M[i]),float(z['par'][i]),f"{roll}/{z['win'][i]}")
    return _c[i]
win=lambda s:'|'.join(str(s).split('|')[:2])+'|'
stroke=lambda i:N.grow(R.pieces(np.asarray(M[i])==1,600),2)
if part=='kept':J=[tuple(int(v) for v in a) for a in np.load(f'{H}v2/rerun/same/s3-{roll}.npz')['info']][:per]
else:
    J=[]
    for i in r.permutation(pool):
        if not 1500<=stroke(i).sum()<=9000:continue
        hs=[k for k in range(len(HW)) if not HW[k].startswith(win(z['win'][i]))];a,p=r.choice(hs,2,False);J.append((int(i),int(a),int(p)))
        if len(J)>=per:break
J=J[:int(os.environ.get('ONLY',999))]
keep=[];_cover=N.cover
first=[None];_patch=N.patch
def patch(*a):
    p=_patch(*a)
    if first[0] is None:first[0]=np.clip(np.rint(p.stack),0,255).astype(int)
    return p
N.patch=patch
def cover(*a,**k):
    first[0]=None;o=_cover(*a,**k);keep[:]=[o];return o
N.cover=cover;HOME=[];HM=[];C2=[];K=('real','ours','paste','prep','none');W={k:[] for k in K};O=[];I=[];S=[];G=[];fail=0;cut=lambda a:np.asarray(a)[...,16:144,16:144]
for i,a,p in J:
    m=stroke(i);m&=(HV[a]>0).all(0);others=pool[[not z['win'][j].startswith(win(z['win'][i])) for j in pool]] if part=='teach' or 1 else pool;L=None
    for n in range(5):
        L,u=N.paint(HV[a],m,[don(int(j)) for j in r.choice(others,min(LOT,len(others)),False)],r)
        if L is not None:break
        fail+=1
    if L is None:print('NO INK for',i,flush=True);continue
    ink=keep[0];b2=N.fit_place(HV[p],ink);b1=N.fit_place(HV[a],ink);pi=N.Covered(b2,np.ones_like(m),ink.outline,ink.face,ink.like);pa,_=N.set_in(pi,b1)
    for k,v in zip(K,(np.asarray(V[i]),L.inked,R.to_grey(pa),L.twin,HV[a])):W[k].append(cut(v)[:16].astype(np.uint8))
    A0=first[0];e=(np.abs(A0-L.inked).max(0)<=1)&(A0>0).all(0);C2.append((e[16:144,16:144].mean(),e[ink.outline].mean(),(ink.outline&L.side).sum()/ink.outline.sum()));j=int(np.flatnonzero(z['win']==u[0].split('/',1)[1])[0]);HOME.append(cut(np.asarray(V[j]))[:16]);HM.append(cut(stroke(j)))
    O.append(cut(ink.outline));G.append(cut(L.key));I.append((i,a,p));S.append(' '.join(u))
f=f'LABS/sameink/run/pub-{tag}-{roll}';np.savez(f'{H}v3/run/{tag}-{roll}.npz',mask=np.stack(O),key=np.stack(G),info=np.array(I),patches=np.array(S),home=np.stack(HM),same=np.array(C2));np.save(f+'_win.t.npy',np.concatenate([np.stack(W[k]) for k in K]+[np.stack(HOME)]));os.replace(f+'_win.t.npy',f+'_win.npy');print(tag,roll,len(I),'of',len(J),'patches',round(float(np.mean([len(s.split()) for s in S])),1),'lots tried again',fail,round(time.time()-t0),'s',flush=True)
