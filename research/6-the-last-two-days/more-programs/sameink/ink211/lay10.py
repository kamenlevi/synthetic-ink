"""lay10.py : DRESSED (the test page, kind 4): real ink of the other rolls (0139, 0009B, 0841; bank without the some closed names) made into ink for PHerc 0211: bent and refitted into the frame of a home crop of the TEACHING place, given the ink-against-papyrus difference measured on that place's own pieces (greys and grain by depth), laid on 0211's fitted papyrus.
Only sure ink under the label (lay9). Look and frames come from PLACE alone (PLACE_A, PLACE_A_1, PLACE_A_3); nothing of a judging place.
 lay10.py look PLACE | lay10.py make TAG PART OF SEED PLACE N"""
import sys,os,time; sys.path[:0]=['LABS/sameink/ink211']; import lay9 as M,lay3n as L,lay5 as M5,numpy as np,cv2; K,G,HO,S,f4,B,EL=L.K,L.G,L.HO,L.S,np.float32,L.B,L.EL; dil=M.dil; BK='DISK/Prizes/SAMEINK/BANK_CLEAN/'
class Other:
    """the bank of the other rolls in the form of L.Donors; `who` = a lot of them at a time"""
    def __init__(s):
        z=np.load(BK+'D.npz'); s.z={k:z[k] for k in ('f','par','roll','win','bank')}; s.z['piece']=np.array(['|'.join(str(w).split('|')[:2]) for w in s.z['win']]); s.V=np.load(BK+'V.npy',mmap_mode='r'); s.R=np.load(BK+'R.npy',mmap_mode='r'); s.all=np.flatnonzero((s.z['bank']!='banned')); s.c={}; s.who=s.all[:0]
    def lot(s,r,n=70): s.c={}; w=np.array([dict([('0139',.5),('0009B',.4),('0841',.1)])[q] for q in s.z['roll'][s.all]]); cnt={q:(s.z['roll'][s.all]==q).sum() for q in ('0139','0009B','0841')}; w/=np.array([cnt[q] for q in s.z['roll'][s.all]]); s.who=r.choice(s.all,n,False,w/w.sum()); M._C.clear()
    get=L.Donors.get
def contrast(D,who):
    """ink less bare papyrus round it: greys and log grain by depth, mean over pieces"""
    o={}
    for i in who:
        X,R,f,lv,E,q=D.get(i); P=K.sheet(X,f); m=(R==1)&(X>0).all(0)
        if m.sum()<800: continue
        l,e=L.about(P,m); o.setdefault(str(D.z['piece'][i]),[]).append((l-lv,e-E))
    return np.mean([np.mean([a[0] for a in v],0) for v in o.values()],0),np.mean([np.mean([a[1] for a in v],0) for v in o.values()],0),len(o)
def look(place):
    D=L.Donors(place); l,e,n=contrast(D,D.who); O=Other(); r=np.random.default_rng(3); out={'l':l,'e':e}; print(place,n,'pieces: ink less papyrus, greys by depth',np.round(l,1).tolist())
    for q in ('0139','0009B','0841'): w=O.all[O.z['roll'][O.all]==q]; O.c={}; a=contrast(O,r.choice(w,min(140,len(w)),False)); out[q+'_l'],out[q+'_e']=a[0],a[1]; print(q,a[2],'pieces',np.round(a[0],1).tolist())
    np.savez(f'{B}LOOK_{place}.npz',**out)
def make(tag,part,of,seed,place,N):
    t0=time.time(); z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(B+'GROUND4.npz')['q4']; D=L.Donors(place); O=Other(); LK=np.load(f'{B}LOOK_{place}.npz'); LK={k:LK[k] for k in LK.files}; r=np.random.default_rng([seed,part,7]); A={k:[] for k in ('real','ours','twin','none')}; MA=[];SR=[];PC=[]; used={}; n=0; tries=0; zero=np.zeros(13)
    while len(MA)<N and tries<3*N:
        if n%10==0: O.lot(r)
        n+=1; tries+=1; j=int(r.choice(D.who)); X,R,f,lv,E,q=D.get(j); full=(X>0).all(0); ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); m0=(R==1).sum()*1.25; ol=None
        for a in r.permutation(O.who)[:30]:
            m=M.K.turn(dil(np.asarray(O.R[a])==1,2),int(r.integers(4)))
            if .8*m0<=m.sum()<=1.35*m0: ol=int(a); break
        if ol is None: continue
        m=K.whole(m,600)&full; me=dil(m,M.W0)&full; want=dil(me,M.OUT+3)&full; T=np.zeros_like(X,f4); got=np.zeros(m.shape,bool); ps={O.z['piece'][ol]}; src=[f'frame {j}',f'outline {ol}']; k=0
        while (m&~got).sum()>.03*m.sum() and k<8:
            cb=M.cover_by(O,m&~got,[b for b in O.who if O.z['piece'][b] not in ps and O.z['par'][b]*D.z['par'][j]>-.02],E,r,.3 if k==0 else .12)
            if not cb: break
            _,cc,b,v,dy,dx=cb[int(r.integers(min(3,len(cb))))]; A1,ok,I=M.frame(O,j,b,v,dy,dx,ff,lv,E,m.shape,m); gn=I&want
            if (gn&~got).sum()<50: break
            ro=str(O.z['roll'][b]); A1=L.refit(A1,ff,LK[ro+'_l'],LK[ro+'_e'],LK['l'],LK['e'])          # the other roll's way of standing out against its papyrus -> this place's way
            if k==0: T=np.where(gn[None],A1,0).astype(f4); got=gn
            else: T,got=M.sew(T,got,A1,gn,ff)
            ps.add(O.z['piece'][b]); src.append(f'{ro} {b}.{v}'); k+=1
        m=K.whole(m&(cv2.morphologyEx(got.astype(np.uint8),cv2.MORPH_CLOSE,EL(2))>0),500)
        if m[16:144,16:144].sum()<1200 or (m&~got).sum()>.04*m.sum(): continue
        me=dil(m,M.W0)&dil(got,2)&full; near=dil(me,6); near[:10]=near[-10:]=False; near[:,:10]=near[:,-10:]=False; i=L.host(g,q,used,r); P0,_,ok=M5.prep4(g,i,j,D); c=0
        while (P0 is None or not (ok|~near).all()) and c<10: i=L.host(g,q,used,r,best=20); P0,_,ok=M5.prep4(g,i,j,D); c+=1
        if P0 is None or not (ok|~near).all(): continue
        w,_=L.edge(T,got&dil(me,M.OUT+3),P0,me,ff); cut=np.s_[:16,16:144,16:144]; A['ours'].append(np.where(ok[None],L.u8(w),0)[cut].astype(np.uint8)); A['real'].append(X[cut]); A['twin'].append(np.where(ok[None],L.u8(P0),0)[cut].astype(np.uint8)); A['none'].append(L.place(g,i)[0][cut]); MA.append(m[16:144,16:144]); SR.append(' | '.join(src)+f' | place {i}'); PC.append(j)
    np.savez(f'{B}{tag}_{part}.npz',mask=np.stack(MA),mask0=np.stack([(np.asarray(D.R[j])==1)[16:144,16:144] for j in PC]),info=np.array([[j,0,0] for j in PC]),sources=np.array(SR),piece=D.z['piece'][PC],place=D.z['place'][PC],**{k:np.stack(v) for k,v in A.items()}); print(tag,part,len(MA),'strokes of',tries,'tries; px',int(np.mean([a.sum() for a in MA])),'tiles',len(used),round(time.time()-t0),'s',flush=True)
if __name__=='__main__': a=sys.argv; look(a[2]) if a[1]=='look' else make(a[2],int(a[3]),int(a[4]),int(a[5]),a[6],int(a[7]))
