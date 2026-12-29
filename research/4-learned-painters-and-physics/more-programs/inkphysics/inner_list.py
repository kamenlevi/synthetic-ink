""""""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P,ink,strokes as ST,bench as BE,feats as FE; from scipy import ndimage as ndi
H=P.H; LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; r=np.random.default_rng(61); X=[];K=[];C=[]; t=time.time()          # C: 0 unknown 1 inked 2 bare (36 cells of 16 px)
def add(V,kind,grp,name,cells): X.append(np.ascontiguousarray(V[:16]).astype(np.uint8)); K.append((kind,int(grp),name)); C.append(cells.astype(np.uint8).ravel())
def crops(V,I,J,ok,grp,name,kmax):
    a,b=(I>.6)&(I+J>.9)&ok,(J>.9)&(I<.02)&ok; n=0
    for y,x in r.permutation([(i,j) for i in range(0,56,3) for j in range(0,56,3)]):
        q=np.s_[y+1:y+7,x+1:x+7]
        if a[q].sum()<5 or b[q].sum()<8: continue
        add(V[:,y*16:y*16+128,x*16:x*16+128],'real',grp,name,np.where(a[q],1,np.where(b[q],2,0))); a[max(0,y-4):y+11,max(0,x-4):x+11]=0; n+=1
        if n==kmax: break
L=[i for i in range(len(W)) if BE.wind(W[i][0]) not in LEARNED and os.path.exists(f'{H}/big/L_a/{i}.npz')]
for i in r.permutation(L):
    if len(X)>=190: break
    z=np.load(f'{H}/big/L_a/{i}.npz'); crops(np.asarray(v[W[i][5]][W[i][6]]),z['I'],z['J'],z['n']>.9,i,W[i][0],2)
n1=len(X); U=json.load(open(f'{H}/out/UP_LIST.json')); u=np.load('DISK/Prizes/atra9/new139up/v.npy',mmap_mode='r'); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r')          # D1b's 150 windows, opened before
for j in r.permutation(len(U)):
    if len(X)>=n1+150: break
    if U[j][2] in LEARNED: continue
    I,J=FE.cells(np.asarray(b0[U[j][0]])); crops(np.asarray(u[U[j][0]]),I,J,np.load(f'{H}/big/U/{j}.npz')['n']>.9,10000+j,U[j][1],2)
n2=len(X); print('real',n1,n2-n1,f'{time.time()-t:.0f}s',flush=True); sp=json.load(open(f'{H}/out/SPEC_IN.json')); sp={k:{a:tuple(b) if isinstance(b,list) else b for a,b in q.items()} for k,q in sp.items()}; g=0
def stroke():
    m=np.zeros((176,176),bool); q=ST.one(r,360)>0; a,b=q.shape; y,x=int(r.integers(max(24,60-a//2),max(25,116-a//2))),int(r.integers(max(24,60-b//2),max(25,116-b//2))); q=q[:176-y,:176-x]; m[y:y+q.shape[0],x:x+q.shape[1]]=q; return m
inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3)))
for i in np.tile(r.permutation(L),4):
    if g>=110: break
    z=np.load(f'{H}/big/L_a/{i}.npz'); bare=(z['J']>.9)&(z['I']<.02)&(z['n']>.9); far=~ndi.maximum_filter((z['I']>0)|(z['I']+z['J']<.3),11,mode='constant',cval=True); c=np.argwhere((ndi.uniform_filter(bare*1.,11,mode='constant')>.9)&far)
    if not len(c): continue
    y,x=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (y,x)); V=np.asarray(v[W[i][5]][W[i][6]][:,y0:y0+176,x0:x0+176]); m=stroke(); e=inner(m)
    if (e==1).sum()<4 or (V.min(0)==0).mean()>.05: continue
    s=int(r.integers(1<<30)); add(V[:,24:152,24:152],'made',g,'twin',e); [add(ink.paint(V,m,q,s)[:,24:152,24:152],'made',g,k,e) for k,q in sp.items()]; g+=1
print('made',g,'places',f'{time.time()-t:.0f}s',flush=True); B=json.load(open(f'{H}/out/BARE92.json')); g=0
for j in range(len(B)):
    if BE.wind(B[j][0]) in LEARNED or g>=55: continue
    Z={s:np.load(f'{H}/big/{s}/{j}.npz') if os.path.exists(f'{H}/big/{s}/{j}.npz') else None for s in ('HOST','HOST3','HOST4')}
    if any(z is None or 'bad' in z.files for z in Z.values()): continue
    k=max(range(3),key=lambda k:(inner(Z['HOST'][f'm{k}'])==1).sum()); e=inner(Z['HOST'][f'm{k}'])
    if (e==1).sum()<4: continue
    add(Z['HOST']['C'][:,24:152,24:152],'fine',g,'twin',e); [add(z[f'V{k}'][:,24:152,24:152],'fine',g,s,e) for s,z in Z.items()]; g+=1
np.savez(f'{H}/big/CARD/IN.npz',v=np.array(X),cells=np.array(C),kind=[k[0] for k in K],grp=[k[1] for k in K],name=[k[2] for k in K]); print(len(X),'windows; fine',g,'places',f'{time.time()-t:.0f}s')
