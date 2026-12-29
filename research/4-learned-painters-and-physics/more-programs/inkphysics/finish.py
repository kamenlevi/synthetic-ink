"""finish.py: THE SCROLL'S OWN UNREAD PAPYRUS FINISHES THE TEACHING. No label is used but by the judge. Calculated ink gives a first linear rule. Strokes are longer than a cell, so a cell whose NEIGHBOURS (not itself, not the cells touching it) look inked is inked more often. Take the cells with the most-inked neighbourhoods and see how THEY look: that is made of ink's true look there, and of what papyrus does by itself around such places. The second part is the same, turned round, for the least-inked neighbourhoods if papyrus is even-handed; ink is not (it is rare and only adds). So look = top + bottom - 2 x all ('lopsided'), or top - all ('plain'). New rule = first look + that look; several rounds. Control: start from a WRONG first rule (made look with its signs shuffled by blocks): must not end up reading.
Whole pieces are not left out: nothing is learned from labels, all papyrus may be used. 95 % by windows."""
import sys,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; er=lambda q:ndi.binary_erosion(np.pad(q>.9,1,constant_values=True))[1:-1,1:-1]; O=json.load(open(f'{H}/out/D2Q.json')); t0=time.time(); n=sys.argv[1]; D=[]
if n=='0139':
    W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=[(d['X'],d['ok'],d['ok']&(d['I']>.6)&(d['I']+d['J']>.9),d['ok']&(d['J']>.9)&(d['I']<.02)) for d in BE.load('a',W,[])]
else:
    for pk in {'0841':['new0841a'],'0009B':['new0009b','new0009b2']}[n]:
        lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
        for i in range(len(lab)): z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=er(z['n']); I,J=FE.cells(np.asarray(lab[i])); D.append((z['X'],ok,ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)))
D=[d for d in D if d[1].sum()>=200]; sd=np.sqrt(np.mean([BE.level(x,ok)[ok].var(0) for x,ok,_,_ in D],0)); Zu=[BE.level(x,ok,sd) for x,ok,_,_ in D]; Zs=[BE.smooth(z,d[1]) for z,d in zip(Zu,D)]; C=np.cov(np.concatenate([z[d[1]][::3] for z,d in zip(Zs,D)]).T); C=C+.05*np.trace(C)/42*np.eye(42); U=[i for i,d in enumerate(D) if d[2].sum()>=4 and d[3].sum()>=50]; den=np.array([D[i][2].sum() for i in U],float); J=[np.random.default_rng(k).integers(0,len(U),len(U)) for k in range(1000)]
def judge(w): return np.array([BE.auc_w(Zs[i]@w,D[i][2],D[i][3]).sum() for i in U])
wt=den**.5; m=np.average([Zs[i][D[i][2]].mean(0)-Zs[i][D[i][3]].mean(0) for i in U],axis=0,weights=wt); val=lambda q,i=slice(None):q[i].sum()/den[i].sum(); R=judge(np.linalg.solve(C,m)); made=np.array(O[{'0139':'no-fine','0841':'range as filed','0009B':'range as filed'}[n]][n][3:]); rep=lambda k,q:print(f'  {k:44s} {val(q):.4f} = {(val(q)-.5)/(val(R)-.5):.2f} of real [{np.percentile([(val(q,i)-.5)/(val(R,i)-.5) for i in J],2.5):.2f}, {np.percentile([(val(q,i)-.5)/(val(R,i)-.5) for i in J],97.5):.2f}]',flush=True)
print(f'PHerc {n}: {len(D)} windows, {len(U)} judged; its own real ink teaches {val(R):.4f}'); rep('made ink, first rule',judge(np.linalg.solve(C,made)))
yy,xx=np.mgrid[-6:7,-6:7]; di=np.hypot(yy,xx); ring=np.exp(-(di/3.)**2/2)*(di>=2.5)*(di<=6.5); ring/=ring.sum(); bars=[(lambda k:k/k.sum())((np.abs(-xx*np.sin(a)+yy*np.cos(a))<=1.)*(di>=2.5)*(di<=6.5)*1.) for a in np.arange(8)*np.pi/8]
def around(s,ok,ks): v=ndi.convolve(ok*1.,ks[0],mode='constant'); return np.stack([ndi.convolve(np.where(ok,s,0),k,mode='constant')/np.maximum(ndi.convolve(ok*1.,k,mode='constant'),.3) for k in ks]).max(0),v>.4
def look(w,ks,q=.1):
    S=[around(Zu[i]@w,D[i][1],ks) for i in range(len(D))]; al=np.concatenate([s[v&D[i][1]] for i,(s,v) in enumerate(S)]); hi,lo=np.quantile(al,[1-q,q]); T=[np.zeros(42)]*3; c=[0]*3; tr=[0,0]
    for i,(s,v) in enumerate(S):
        k=v&D[i][1]; a,b=k&(s>hi),k&(s<lo); T=[T[0]+Zu[i][a].sum(0),T[1]+Zu[i][b].sum(0),T[2]+Zu[i][k].sum(0)]; c=[c[0]+a.sum(),c[1]+b.sum(),c[2]+k.sum()]; tr[0]+=(a&D[i][2]).sum(); tr[1]+=(b&D[i][2]).sum()
    t,b,a=[x/max(y,1) for x,y in zip(T,c)]; return t+b-2*a,t-a,(tr[0]/c[0],tr[1]/c[1])
nrm=lambda v:v/np.sqrt(v@np.linalg.solve(C,v)); sh=np.random.default_rng(1).permutation(42); wrong=made*np.where(np.arange(42)//6%2==0,-1,1)
for nm,first in (('made ink',made),('WRONG first rule',wrong)):
    for kn,ks in (('ring',[ring]),('bars',bars)):
        for how in (0,1):
            v=nrm(first)
            for r in range(4):
                l=look(np.linalg.solve(C,v),ks); L=nrm(l[how]); 
                if r==0: rep(f'{nm}, {kn}, {("lopsided","plain")[how]}: that look alone',judge(np.linalg.solve(C,L)))
                v=nrm(nrm(first)+(1. if r else .7)*L)
            rep(f'{nm}, {kn}, {("lopsided","plain")[how]}: first + look, 4 rounds',judge(np.linalg.solve(C,v))); print(f'      ink among the top tenth of neighbourhoods {l[2][0]:.3f}, the bottom tenth {l[2][1]:.3f}; {time.time()-t0:.0f}s',flush=True)
