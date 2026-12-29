"""strange_add.py: the recipe for a stranger scroll (SPEC_STRANGE.json: cracked plates, own mass 5-100 a stroke, half-way face + .5) on the SAME 110 bare places and strokes as the winner's reading list: inner_list.py's lot is drawn again step by step; every untouched twin must equal the stored one to the last bit. Joined to IN.npz as kind 'made', name 'str'; then the list is put in order of worth (the card stops by the clock)."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,patch as P,ink,strokes as ST,bench as BE,feats as FE,face2 as F2,rd; from scipy import ndimage as ndi
H=P.H; LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); r=np.random.default_rng(61); t=time.time(); nX=0; K=f'{H}/big/CARD/IN.npz'
def crops(I,J,ok,kmax):
    global nX
    a,b=(I>.6)&(I+J>.9)&ok,(J>.9)&(I<.02)&ok; n=0
    for y,x in r.permutation([(i,j) for i in range(0,56,3) for j in range(0,56,3)]):
        q=np.s_[y+1:y+7,x+1:x+7]
        if a[q].sum()<5 or b[q].sum()<8: continue
        nX+=1; a[max(0,y-4):y+11,max(0,x-4):x+11]=0; n+=1
        if n==kmax: break
L=[i for i in range(len(W)) if BE.wind(W[i][0]) not in LEARNED and os.path.exists(f'{H}/big/L_a/{i}.npz')]
for i in r.permutation(L):
    if nX>=190: break
    z=np.load(f'{H}/big/L_a/{i}.npz'); crops(z['I'],z['J'],z['n']>.9,2)
n1=nX; U=json.load(open(f'{H}/out/UP_LIST.json'))
for j in r.permutation(len(U)):
    if nX>=n1+150: break
    if U[j][2] in LEARNED: continue
    I,J=FE.cells(rd.win('DISK/Prizes/atra9/new139up/b0.npy',U[j][0])); crops(I,J,np.load(f'{H}/big/U/{j}.npz')['n']>.9,2)
print('real',n1,nX-n1,f'{time.time()-t:.0f}s',flush=True)
def stroke():
    m=np.zeros((176,176),bool); q=ST.one(r,360)>0; a,b=q.shape; y,x=int(r.integers(max(24,60-a//2),max(25,116-a//2))),int(r.integers(max(24,60-b//2),max(25,116-b//2))); q=q[:176-y,:176-x]; m[y:y+q.shape[0],x:x+q.shape[1]]=q; return m
inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3))); par,fc=json.load(open(f'{H}/out/SPEC_STRANGE.json'))['strange']; par={a:tuple(b) if isinstance(b,list) else b for a,b in par.items()}; I=np.load(K); I={q:I[q] for q in I.files}; tw={int(g):i for i,g in enumerate(I['grp']) if I['kind'][i]=='made' and I['name'][i]=='twin'}; g=0; N=[];C=[]; same=0
for i in np.tile(r.permutation(L),4):
    if g>=110: break
    z=np.load(f'{H}/big/L_a/{i}.npz'); bare=(z['J']>.9)&(z['I']<.02)&(z['n']>.9); far=~ndi.maximum_filter((z['I']>0)|(z['I']+z['J']<.3),11,mode='constant',cval=True); c=np.argwhere((ndi.uniform_filter(bare*1.,11,mode='constant')>.9)&far)
    if not len(c): continue
    y,x=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (y,x)); w=rd.win(f'{P.A}/y139{W[i][5]}/v.npy',W[i][6]); V=w[:,y0:y0+176,x0:x0+176]; m=stroke(); e=inner(m)
    if (e==1).sum()<4 or (V.min(0)==0).mean()>.05: continue
    s=int(r.integers(1<<30)); same+=int((V[:16,24:152,24:152]==I['v'][tw[g]]).all() and (e.ravel()==I['cells'][tw[g]]).all()); ya,xa=max(0,y0-24),max(0,x0-24); big=w[:,ya:y0+200,xa:x0+200]; f=F2.half(big,78.)[0][y0-ya:y0-ya+176,x0-xa:x0-xa+176]+fc.get('shift',0.); d,_,_=ink.change(V,m,par,s,f=f.astype(np.float32)); N.append(np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8)[:16,24:152,24:152]); C.append(e.ravel()); g+=1
assert same==g==110,(same,g); d=np.array([(a.astype(int)-I['v'][tw[k]])[:,24:104,24:104].mean((1,2)) for k,a in enumerate(N)]).mean(0); print('all',same,'twins equal; mean change by layer',d.round(1).tolist()); k=~(I['name']=='str'); v=np.concatenate([I['v'][k],np.array(N)]); kind=np.concatenate([I['kind'][k],['made']*g]); grp=np.concatenate([I['grp'][k],np.arange(g)]); name=np.concatenate([I['name'][k],['str']*g]); cells=np.concatenate([I['cells'][k],np.array(C,np.uint8)])
RANK={'str':1,'twin':1,'seam':2,'mbare':2,'nf':3,'r3':3,'HOST3':4,'sunk':4,'skin':4,'skintwin':4,'inkcol':5,'barecol':5,'HOST':6,'r1':7,'HOST4':8,'f50':9}; o=np.argsort([0 if a=='real' else RANK[str(b)] for a,b in zip(kind,name)],kind='stable'); np.savez(K+'.tmp.npz',v=v[o],cells=cells[o],kind=kind[o],grp=grp[o],name=name[o]); os.replace(K+'.tmp.npz',K); print('JOINED',len(o),'windows, in order of worth',f'{time.time()-t:.0f}s')
