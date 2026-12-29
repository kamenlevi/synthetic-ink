"""lists_e9.py: what epoch 9 (the best net's first version, a stranger to 0139 and Paris 4) will be asked besides big/CARD/IN.npz. (C) big/CARD/IN3.npz: lab faint's 444 crops of 0139 on open windows it holds stored softloss answers for (add_best.py), so that small nets can be added to a net that does NOT know the scroll. (D) big/CARD/IN4.npz: PHerc Paris 4 (labels opened at 16:58, development): real = up to 22 crops a surface with inked and bare cells (every sheet once), in both layer orders (real, turn), and 64 bare places (8 a surface) with the untouched twin, thick cracked ink ON the sheet (thick, the kind that lies there), thin film in the face (thin, SPEC_R7), and rough (no ink). Same form as IN.npz: v [16,128,128], cells, kind, grp, name."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats,ink,strokes as SK,face2 as F2,bench as BE,p4s_maps as PM,rd; import feat4 as F4,lab4; from scipy import ndimage as ndi
H=PM.H; t=time.time(); r=np.random.default_rng(94); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json'))
if not os.path.exists(f'{H}/big/CARD/IN3.npz'):
    LE={16,17,28,29,35,39,40,41,43,44,45,46}; key={(q[5],q[6]):i for i,q in enumerate(W) if os.path.exists(f'{H}/big/L_a/{i}.npz')}; T='DISK/Prizes/faint/'; X=[];K=[]
    for m in ('r1','r3_y139b','r3_y139c'):
        z=np.load(T+m+'_m.npz'); w,pk=z['w'],str(z['pack'])[-1]; V=np.load(T+m+'.npz')['v']
        for i in range(len(w)):
            k=key.get((pk,int(w[i])))
            if k is not None and BE.wind(W[k][0]) not in LE: X.append(V[i]); K.append((('r1','r3_y139b','r3_y139c').index(m),i))
    np.savez(f'{H}/big/CARD/IN3.npz',v=np.array(X,np.uint8),src=np.array(K)); print('IN3',len(X),'crops',f'{time.time()-t:.0f}s',flush=True)
JU=np.load(f'{H}/big/P4S/JUDGE.npz'); JU={k:JU[k] for k in JU.files}; base=json.load(open(f'{H}/out/SPEC_R7.json'))['stranger'][0]; tup=lambda p:{k:tuple(x) if isinstance(x,list) else x for k,x in p.items()}; P=dict(thr=70.,K='p4',air=42.); X=[];C=[];KI=[];G=[];NM=[]; g=0; j=0; add=lambda v,c,k,g_,n:(X.append(np.clip(np.rint(v[:16]),0,255).astype(np.uint8)),C.append(c.astype(np.uint8).ravel()),KI.append(k),G.append(g_),NM.append(n))
inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3)))
for si,s in enumerate(PM.SEGS):
    n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; I,S=lab4.labels(s,*n.shape); ok=PM.er(n)&JU[s]; a,b=ok&(I>.6)&(S>.9),ok&(S>.9)&(I<.02); by=[(y,x) for y in range(n.shape[0]//64) for x in range(n.shape[1]//64) if a[y*64:y*64+64,x*64:x*64+64].sum()>=25 and b[y*64:y*64+64,x*64:x*64+64].sum()>=60]; nr=0; cc=F4.Cache(s,200)
    for q in r.permutation(len(by))[:12]:
        if nr>=22: break
        y,x=by[q]; V=F4.block(cc,int(y),int(x))[:,32:-32,32:-32]; A,B=a[y*64:y*64+64,x*64:x*64+64].copy(),b[y*64:y*64+64,x*64:x*64+64]; k=0
        for i_,j_ in r.permutation([(u,w) for u in range(0,56,3) for w in range(0,56,3)]):
            e=np.s_[i_+1:i_+7,j_+1:j_+7]
            if A[e].sum()<5 or B[e].sum()<8: continue
            v=V[:,i_*16:i_*16+128,j_*16:j_*16+128]; c=np.where(A[e],1,np.where(B[e],2,0)); add(v,c,'real',1000*si+int(q),'real'); add(v[:16][::-1],c,'turn',1000*si+int(q),'turn'); A[max(0,i_-4):i_+11,max(0,j_-4):j_+11]=0; k+=1; nr+=1
            if k==2 or nr>=22: break
    nb=0
    for jb in [q for q in range(64) if str(np.load(f'{H}/big/D2/R7_P4_{q}.npz')['seg'])==s]:
        if nb>=8: break
        y,x=np.load(f'{H}/big/D2/R7_P4_{jb}.npz')['yx']; V=F4.block(cc,int(y),int(x))[:,32:-32,32:-32]; bare=ndi.uniform_filter((ok&(I==0))[y*64:y*64+64,x*64:x*64+64]*1.,13,mode='constant')>.97; c=np.argwhere(bare)
        if not len(c): continue
        u,w=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (u,w)); v=V[:,y0:y0+176,x0:x0+176]; m=np.zeros((176,176),bool); q=SK.one(r,360)>0; a_,b_=q.shape; ya,xa=int(r.integers(max(24,60-a_//2),max(25,116-a_//2))),int(r.integers(max(24,60-b_//2),max(25,116-b_//2))); q=q[:176-ya,:176-xa]; m[ya:ya+q.shape[0],xa:xa+q.shape[1]]=q; e=inner(m)
        if (e==1).sum()<4 or (v.min(0)==0).mean()>.05: continue
        sd=int(r.integers(1<<30)); cut=np.s_[:,24:152,24:152]; add(v[cut],e,'made',g,'twin'); pt=lambda par,f:np.where(v>0,np.clip(v+ink.change(v,m*1.,dict(tup(dict(base,**par)),**P),sd,f=f.astype(np.float32))[0],1,255),0); rf=ink.face(v,70.); add(pt(dict(soakrange=[],soak=1.4,platep=1.),rf+3.5)[cut],e,'made',g,'thick'); add(pt({},F2.half(v,70.)[0]+.5)[cut],e,'made',g,'thin'); o=ndi.gaussian_filter(m.astype(np.float32),1.5); add(np.clip(v+.15*o*(v-ndi.gaussian_filter(v,(0,3,3))),0,255)[cut],e,'made',g,'rough'); g+=1; nb+=1
    print(s,'real crops',nr,'bare places',nb,f'{time.time()-t:.0f}s',flush=True)
np.savez(f'{H}/big/CARD/IN4.npz',v=np.array(X),cells=np.array(C),kind=np.array(KI),grp=np.array(G),name=np.array(NM)); print('IN4',len(X),'windows',dict(zip(*np.unique(NM,return_counts=True))),f'{time.time()-t:.0f}s')
