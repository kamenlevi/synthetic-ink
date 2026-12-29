"""squares22.py count|build: THE LIST FOR the test page: squares of 3 x 3 crops side by side (18 x 18 cells of 16 px, 288 px = 2.7 mm) on OPEN windows of PHerc 0139, windings the winner's FINAL net never met by name (out/TAUGHT_0139.json: the judge's reading of the maker's list, 27 windings, and 44, 46), by rule and by lot, none overlapping another.
 S (first): round every loud bare spot that STORED answers of this net already show (lab faint's crops: 3 or more connected cells at -.21 log odds or more, all of them bare), the spot in the middle, the square pushed back into the window if it must.
 B: 70 % or more of the cells surely bare, at most 2 % inked. L: 15 or more inked cells and 30 % or more bare. By lot, at most two of a kind a window, S and B together 120, L 100.
Every square: 95 % or more of its cells with papyrus. Labels choose the squares and are stored beside them to count with afterwards; the marks themselves are found by the net alone.
-> big/LAY/IN_MARKS.npz: v [m,16,128,128], scroll, packs (empty), sq, pos (0 to 8), kind, win, wind, sheet, cells [m,36]; S first, then B and L in turn by lot, whole squares, so that a turn cut by the clock leaves a fair rest."""
import json,os,sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,rd,feats as FE; from scipy import ndimage as ndi
H='LABS/inkphysics'; A='DISK/Prizes/atra9'; LE=set(json.load(open(f'{H}/out/TAUGHT_0139.json'))['taught']); WD=json.load(open(f'{H}/out/WIND.json')); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; t=time.time(); sw=np.lib.stride_tricks.sliding_window_view; r=np.random.default_rng(2222); W={}
for a,i in [('y',i) for i in range(len(O)) if os.path.exists(f'{H}/big/L_a/{i}.npz')]+[('u',j) for j in range(len(U)) if U[j][0] not in shut]:
    wd=WD[O[i][0]] if a=='y' else U[i][2]
    if wd in LE: continue
    if a=='y': z=np.load(f'{H}/big/L_a/{i}.npz'); I,J,ok=z['I'],z['J'],z['n']>.9; sh,pk,ix=O[i][0],'y139'+O[i][5],O[i][6]
    else: I,J=FE.cells(rd.win(f'{A}/new139up/b0.npy',U[i][0])); ok=np.load(f'{H}/big/U/{i}.npz')['n']>.9; sh,pk,ix=U[i][1],'new139up',U[i][0]
    C=np.where((I>.6)&(I+J>.9)&ok,1,np.where((J>.9)&(I<.02)&ok,2,0)).astype(np.uint8); W[pk,ix]=dict(C=C,ok=ok,wd=wd,sheet=str(sh),b=sw(C==2,(18,18)).mean((2,3)),k=sw(C==1,(18,18)).sum((2,3)),n=sw(ok,(18,18)).mean((2,3)),used=np.zeros((64,64),bool),cnt={'B':0,'L':0})
IN=np.zeros((47,47),bool); IN[1:46,1:46]=True          # a crop reaches one cell beyond the square on every side
def free(w,y,x): return not w['used'][y:y+18,x:x+18].any()
def take(w,y,x): w['used'][y:y+18,x:x+18]=True
S=[]; T='DISK/Prizes/faint/'; seen=0
for a,m in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    z=np.load(T+m+'.npz'); w_,yy,xx,pk='w y x'.split() and z['w'],z['y'],z['x'],'y139'+str(z['pack'])[-1]; P=np.load(T+a+'.npz')['p']; P=P[:322] if m=='r3_y139b_m' else P[322:] if m=='r3_y139c_m' else P
    for i in range(len(w_)):
        w=W.get((pk,int(w_[i])))
        if w is None: continue
        p=np.clip(P[i],1e-5,1-1e-5); g=np.log(p/(1-p)).reshape(6,16,6,16).mean((1,3)); cy,cx=(int(yy[i])+16)/16,(int(xx[i])+16)/16; l,k=ndi.label(g>=-.21,np.ones((3,3)))
        for c in range(1,k+1):
            q=np.argwhere(l==c)
            if len(q)<3: continue
            Y,X=np.rint(q[:,0]+cy).astype(int),np.rint(q[:,1]+cx).astype(int); f=(Y<64)&(X<64)
            if not f.all() or not (w['C'][Y,X]==2).all(): continue
            seen+=1; y,x=(int(np.clip(round(v.mean())-9,1,45)) for v in (Y,X))
            if w['n'][y,x]>=.95 and free(w,y,x): take(w,y,x); S.append((pk,int(w_[i]),y,x,'S'))
B=[];L=[]; keys=list(W); cand={k:[] for k in 'BL'}
for q in keys: w=W[q]; ok=IN&(w['n']>=.95); [cand['B'].append((q,y,x)) for y,x in np.argwhere(ok&(w['b']>=.7)&(w['k']<=6))]; [cand['L'].append((q,y,x)) for y,x in np.argwhere(ok&(w['k']>=15)&(w['b']>=.3))]
for kind,out,want in (('B',B,120-len(S)),('L',L,100)):
    c=cand[kind]; byw={}
    for q,y,x in c: byw.setdefault(q,[]).append((y,x))
    ks=list(byw)
    for rnd in (0,1):
        for j in r.permutation(len(ks)):
            if len(out)>=want: break
            q=ks[j]; w=W[q]
            for u in r.permutation(len(byw[q]))[:60]:
                y,x=byw[q][u]
                if free(w,y,x) and w['cnt'][kind]<=rnd: take(w,y,x); w['cnt'][kind]+=1; out.append((*q,int(y),int(x),kind)); break
Q=S+[q for p in zip(B,L) for q in p]+B[len(L):]+L[len(B):]; lab=lambda q:W[q[0],q[1]]['C'][q[2]:q[2]+18,q[3]:q[3]+18]; print(f'{len(W)} windows on {len({w["wd"] for w in W.values()})} windings; loud bare spots in stored answers {seen}; squares S {len(S)}, B {len(B)} (of {len(cand["B"])} positions), L {len(L)} (of {len(cand["L"])}); together {len(Q)} squares = {9*len(Q)} crops, {9*len(Q)*.246/60:.1f} minutes at .246 s; surely bare cells {sum(int((lab(q)==2).sum()) for q in Q)}, inked {sum(int((lab(q)==1).sum()) for q in Q)}; windings S+B {len({W[q[0],q[1]]["wd"] for q in S+B})}, L {len({W[q[0],q[1]]["wd"] for q in L})}  {time.time()-t:.0f}s',flush=True)
if sys.argv[1]=='build':
    V=[];K=[];CE=[]; order={}
    for n,q in enumerate(Q): order.setdefault(q[:2],[]).append(n)
    cut={}
    for (pk,ix),ns in order.items():
        v=rd.win(f'{A}/{pk}/v.npy',ix)[:16]
        for n in ns:
            _,_,y,x,_=Q[n]; cut[n]=[(v[:,(y+6*a)*16-16:(y+6*a)*16+112,(x+6*b)*16-16:(x+6*b)*16+112].copy(),W[pk,ix]['C'][y+6*a:y+6*a+6,x+6*b:x+6*b+6].ravel()) for a in range(3) for b in range(3)]
    for n,q in enumerate(Q):
        for p,(v,c) in enumerate(cut[n]): assert v.shape==(16,128,128),(v.shape,q); V.append(v); CE.append(c); K.append((n,p,q[4],f'{q[0]}_{q[1]}',W[q[0],q[1]]['wd'],W[q[0],q[1]]['sheet']))
    g=lambda k:np.array([x[k] for x in K]); f=f'{H}/big/LAY/IN_MARKS.npz'; np.savez(f+'.tmp.npz',v=np.array(V,np.uint8),scroll=np.array(['PHerc 0139']*len(V)),packs=np.array([],str),sq=g(0),pos=g(1),kind=g(2),win=g(3),wind=g(4),sheet=g(5),cells=np.array(CE,np.uint8),yx=np.array([[q[2],q[3]] for q in Q])); os.replace(f+'.tmp.npz',f); print('stored',len(V),'crops',f'{time.time()-t:.0f}s')
