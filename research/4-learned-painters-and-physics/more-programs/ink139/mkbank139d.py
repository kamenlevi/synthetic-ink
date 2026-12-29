""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; from collections import defaultdict,Counter; import read_clear as R, hashlib
MT='LABS/match'; H='LABS/ink139'; b=32; W=b+4; F=np.load(f'{C2.OUT}/FM_clearS.npz'); F={k:F[k] for k in ('sd','t','win','place','scroll')}; ST={l.split('\t')[0] for l in open('LABS/checks/work/ext2b/LIST_764.tsv').read().splitlines()[1:] if l}; at=np.flatnonzero((F['scroll'].astype(str)=='PHerc0139')&np.isin(F['win'].astype(str),sorted(ST))); M=np.load(H+'/big/META.npz'); M={k:M[k] for k in ('i','sd')}; back={int(i):n for n,i in enumerate(M['i'])}; FB=f'{H}/BANK_0139d_32.npz'
def pick(sds,places,allow):
    g=np.random.default_rng([909500,139,b]); up=np.unique(places); per=int(np.ceil(3000/len(up))); want=defaultdict(list)
    for p in up:
        c=np.flatnonzero((places==p)&allow); n=0
        if not len(c): continue
        for _ in range(per*40):
            if n>=per: break
            j=int(g.choice(c)); y,x=(int(v) for v in g.integers(8,121-W,2)); d=sds[j][y:y+W,x:x+W]
            if (d<=0).mean()<.08: continue
            want[j].append((y,x)); n+=1
    return want
sd8=lambda d: cv2.resize(np.clip(d,-8,6).astype(np.float32),(8,8),interpolation=cv2.INTER_AREA).ravel()
def blocks(want,crop):
    """crop(j) -> letter, near, far2 crops and the sd map, or None; yields ink, bare (minus the near spot's level per layer), sd block, j, y, x"""
    for j in sorted(want):
        r=crop(j)
        if r is None: continue
        L_,N_,B_,sd=r; K=(sd<=2)&(N_>0).all(0); lev=N_[:,K].mean(1)[:,None,None]; ok=(L_>0).all(0)&(B_>0).all(0)
        for y,x in want[j]:
            q=(slice(y,y+W),slice(x,x+W))
            if ok[q].all(): yield np.rint(L_[(slice(None),)+q]-lev).astype(np.int16),np.rint(B_[(slice(None),)+q]-lev).astype(np.int16),sd[q],j,y,x
X={v:np.load(f'{H}/big/X_{v}.npy',mmap_mode='r') for v in ('LIE','MOVED')}; NB_=np.load(H+'/big/X_bare.npy',mmap_mode='r'); pl=F['place'][at].astype(str); f32=lambda a: np.array(a).astype(np.float32)
def mine(v,far=2):
    def c(j):
        n=back.get(int(at[j])); return None if n is None else (f32(X[v][n]),f32(NB_[n,0]),f32(NB_[n,far]),M['sd'][n])
    return c
if sys.argv[1]=='cut':
    hashlib.md5(open(MT+'/BANK_0139_32_DONORS.tsv','rb').read()).hexdigest()=='2956a1438a34c552a76a67846c4acf61' or exit('donor list'); D={int(l.split('\t')[1]) for l in open(MT+'/BANK_0139_32_DONORS.tsv').read().splitlines()[1:]}; allow=np.array([j in D and int(at[j]) in back for j in range(len(at))]); w=pick(F['sd'][at],pl,allow); n=sum(map(len,w.values())); I=np.empty((n,17,W,W),np.int16); B=np.empty_like(I); T=[]; J=[]; k=0
    for ink,bare,sd,j,y,x in blocks(w,mine('MOVED')): I[k],B[k]=ink,bare; T.append(sd8(sd)); J.append(j); k+=1
    np.savez(FB,ink=I[:k],bare=B[:k],sd8=np.array(T,np.float32),donor=np.array(J),place=pl[J],side='0139',block=b); c=Counter(J); assert set(J)<=D and {F['win'][at[j]].astype(str) for j in J}<=ST
    open(H+'/BANK_0139d_32_DONORS.tsv','w').write('place\tletter\tblocks\n'+''.join(f'{pl[j]}\t{j}\t{c[j]}\n' for j in sorted(c,key=lambda j:(pl[j],j)))); print('blocks',k,'letters',len(c),'places',len(set(pl[J])),'windows',len({F['win'][at[j]] for j in J}),'most a letter',max(c.values()),'md5',hashlib.md5(open(FB,'rb').read()).hexdigest())
else:
    A=np.load(f'{C2.OUT}/F_clearS.npy',mmap_mode='r'); sh=json.load(open(H+'/out/OFFSET_0139.json'))['windows']; win=F['win'][at].astype(str)
    old=lambda j: (f32(A[at[j],0]),f32(A[at[j],1]),f32(A[at[j],2]),F['sd'][at[j]]); w0=pick(F['sd'][at],pl,np.ones(len(at),bool)); saved=np.load(MT+'/BANK_0139_32.npz')['sd8']
    D=set(int(l.split('\t')[1]) for l in open(MT+'/BANK_0139_32_DONORS.tsv').read().splitlines()[1:]); allow=np.array([j in D and int(at[j]) in back for j in range(len(at))]); w1=pick(F['sd'][at],pl,allow); fine=lambda v: v-np.stack([P_ for P_ in cv2.GaussianBlur(np.moveaxis(v,0,-1),(0,0),2.).transpose(2,0,1)])
    def meas(it):
        o=[]; T=[]
        for ink,bare,sd,j,y,x in it:
            k=sd<=-2; T.append(sd8(sd)); k=k if k.sum()>=40 else sd<=0; a,c=ink.astype(np.float32),bare.astype(np.float32); fa,fc=fine(a)[:,k],fine(c)[:,k]; o.append((j,y,x,np.concatenate([a[:,k].mean(1)-c[:,k].mean(1),.5*np.log((fa**2).mean(1)/(fc**2).mean(1))])))
        return o,np.array(T)
    O,T=meas(blocks(w0,old)); print('CONTROL rebuilt blocks',len(O),'saved',len(saved),'distance maps equal',bool(len(T)==len(saved) and np.array_equal(T,saved))); N,_=meas(blocks(w1,mine('MOVED'))); PM,_=meas(blocks(w0,mine('MOVED'))); PL,_=meas(blocks(w0,mine('LIE')))
    ins=on=unk=0; per=defaultdict(lambda:[0,0])
    for j,y,x,_ in O:
        a,c=sh[win[j]]['move']; t=np.pad(F['t'][at[j]].astype(int),((0,40),(0,40)),constant_values=-1); q=t[y+a:y+a+W,x+c:x+c+W]; k=F['sd'][at[j]][y:y+W,x:x+W]<=0; ins+=k.sum(); unk+=(k&(q<0)).sum(); on+=(k&(q>=128)).sum(); per[pl[j]][0]+=(k&(q>=128)).sum(); per[pl[j]][1]+=(k&(q>=0)).sum()
    v=np.array(list(per.values()),float); g=np.random.default_rng(0); r=[(lambda s:s[:,0].sum()/s[:,1].sum())(v[g.integers(0,len(v),len(v))]) for _ in range(2000)]; print(f'1. of the px under the stroke in the old blocks, on the moved label: {on/(ins-unk):.3f} [{np.quantile(r,.025):.3f}, {np.quantile(r,.975):.3f}] (places {min(v[:,0]/v[:,1]):.2f} to {max(v[:,0]/v[:,1]):.2f}; {unk} of {ins} px unknown)')
    t=lambda q,d: f'{q[0]:+.{d}f} [{q[1]:+.{d}f}, {q[2]:+.{d}f}]'; key={(a[0],a[1],a[2]):a[3] for a in PL}; PM=[a for a in PM if a[:3] in key]; pr=lambda L: (np.array([a[3] for a in L]),R.Boot(pl[[a[0] for a in L]])); S=dict(old=pr(O),new=pr(N),pair=(np.array([a[3]-key[a[:3]] for a in PM]),R.Boot(pl[[a[0] for a in PM]]))); print('blocks: old',len(O),'new',len(N),'pairs',len(PM))
    for nm,o,d in (('2. ink minus twin, grey',0,2),('3. fine detail, log ratio',17,3)):
        print(nm,'| layer | old bank | new bank | PAIRED moved minus lie')
        for l in range(17): print(f'  {l:2d} | '+' | '.join(t(B(V[:,o+l]),d) for V,B in S.values()))
        for a,c in ((4,8),(4,10),(8,13)): print(f'  {a}-{c-1} | '+' | '.join(t(B(V[:,o+a:o+c].mean(1)),d) for V,B in S.values()))
    print('share of blocks brighter than their twin, 4-9: old',t(S['old'][1]((S['old'][0][:,4:10].mean(1)>0)*1.),2),'new',t(S['new'][1]((S['new'][0][:,4:10].mean(1)>0)*1.),2))
