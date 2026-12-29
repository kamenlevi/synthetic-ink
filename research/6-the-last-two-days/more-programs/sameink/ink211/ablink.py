"""ablink.py make|read : INSIDE the stroke now: the window stays at home, only the ink is changed. Which kind of mixture of two real inks does the net still see as ink? One crop a piece of PLACE_A (and a second one), the other ink = another whole piece in the same place."""
import sys,os; sys.path[:0]=["LABS/sameink/ink211"]; import lay8 as M,lay3n as L,lay5 as M5,numpy as np,cv2,time; G,HO,f4,EL,K=L.G,L.HO,np.float32,L.EL,L.K; dil=M.dil; O='LABS/sameink/run/abk-PLACE_A'
N=['home','another whole piece','sum .8 .6','stronger feature stays','fine own, coarse other','coarse own, fine other','upper own, deep other','deep own, upper other','three inks, stronger feature','stronger feature by layers of 3']
if sys.argv[1]=='make':
    D=L.Donors('PLACE_A'); r=np.random.default_rng(8); W=[];Q=[]; pc=D.z['piece']
    js=[]
    for p in sorted(set(pc[D.who])): c=[int(a) for a in D.who if pc[a]==p]; js+=[int(a) for a in r.permutation(c)[:2]]
    for j in js:
        X,R,f,lv,E,q=D.get(j); full=(X>0).all(0); m=dil(R==1,2)&full; me=dil(R==1,10)&full
        if full.mean()<.9: continue
        ff=HO.full(np.where(f>1,f,0),full&(f>1),9.); xf=X.astype(f4); T=[]
        ps={pc[j]}
        for n in range(2):
            A=np.zeros_like(xf); g=np.zeros(m.shape,bool); k=0
            while (me&~g).sum()>.03*me.sum() and k<6:
                cb=M.cover_by(D,me&~g,[b for b in D.who if pc[b] not in ps and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.1)
                if not cb: break
                _,cc,b,v,dy,dx=cb[int(r.integers(min(2,len(cb))))]; B_,ok,I=M.frame(D,j,b,v,dy,dx,ff,lv,E,m.shape); gn=I&me
                if (gn&~g).sum()<50: break
                if k==0: A=np.where(gn[None],B_,0).astype(f4); g=gn
                else: A,g=M.sew(A,g,B_,gn,ff)
                ps.add(pc[b]); k+=1
            if (me&~g).sum()>.08*me.sum(): break
            T.append((A,g))
        if len(T)<2: continue
        c=me&T[0][1]&T[1][1]; mm=m&c; lay=lambda V:L.edge(np.where(c[None],V,0).astype(f4),c,xf,me&c,ff)[0]; own=np.where(c[None],xf,0).astype(f4); a,b,b3=own,T[0][0],T[1][0]; n_=G(c.astype(f4),3.)+1e-3; nf=lambda V:np.where(c[None],V,np.stack([G(q_*c,3.) for q_ in V])/n_[None]).astype(f4); fit=lambda V:(lambda W_:[W_:=L.refit(W_,ff,*L.about(K.sheet(np.clip(W_,1,255),ff),mm),*L.about(K.sheet(np.clip(nf(a),1,255),ff),mm)) for _ in range(2)][-1])(nf(V)); lo=lambda V,s:np.stack([G(q_,s) for q_ in nf(V)]); z=np.arange(17,dtype=f4)[:,None,None]; u=ff[None]-z; up=1/(1+np.exp((u-2.5)/.7))
        s=M.add(a,b,c,ff,mm); fu=M.fuse(a,b,c,ff,mm); f1=fit(a-lo(a,3.)+lo(b,3.)); f2=fit(b-lo(b,3.)+lo(a,3.)); u1=fit(up*nf(a)+(1-up)*nf(b)); u2=fit((1-up)*nf(a)+up*nf(b)); t3=M.fuse(M.fuse(a,b,c,ff,mm),b3,c,ff,mm); bl=(np.floor((u+20)/3).astype(int)%2)==0; l3=fit(np.stack([G(q_,.01) if False else q_ for q_ in np.where(bl,nf(a),nf(b))]))
        W.append([L.u8(np.where(full[None],v,0))[:16,16:144,16:144]*full[None,16:144,16:144] for v in (xf,lay(b),lay(s),lay(fu),lay(f1),lay(f2),lay(u1),lay(u2),lay(t3),lay(l3))]); Q.append(mm[16:144,16:144])
    W=np.array(W,np.uint8); np.save(O+'_win.t.npy',W.transpose(1,0,2,3,4).reshape(-1,16,128,128)); os.replace(O+'_win.t.npy',O+'_win.npy'); np.savez(O+'.npz',m=np.stack(Q)); print(W.shape)
else:
    t=time.time()
    while not (os.path.exists(O+'_out.npy') and os.path.getmtime(O+'_out.npy')>os.path.getmtime(O+'_win.npy')) and time.time()-t<110: time.sleep(1)
    m=np.load(O+'.npz')['m'][:,16:112,16:112]; y=np.load(O+'_out.npy').reshape(len(N),len(m),96,96); a=np.array([[y[k][i][m[i]].mean() for i in range(len(m)) if m[i].any()] for k in range(len(y))]); d=a-a[0]
    for k,n in enumerate(N): print(f'{n:34s} {a[k].mean():.3f}  against home {d[k].mean():+.3f} +- {d[k].std()/len(d[k])**.5:.3f}  | against another whole piece {(a[k]-a[1]).mean():+.3f} +- {(a[k]-a[1]).std()/len(d[k])**.5:.3f}')
