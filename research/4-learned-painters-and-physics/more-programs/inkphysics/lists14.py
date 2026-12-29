"""lists14.py lot|build: FRESH PLACES on PHerc Paris 4 for the test page: crops of 128 px on the eight surfaces of layout/RESULT_P4.md that share NO PIXEL with anything epoch 9 has read there (the lot of the test page, the bare places of the made strokes, the lot of the test page: all three replayed from the seeds of lists10.py and checked against what it stored). Labels choose the BLOCKS of 1,024 px (40 or more inked and 100 or more bare cells of 16 px, else nothing can be counted there), never the crops: six blocks a surface by lot, those of which nothing was read before first; six crops a block by lot, their judged cells (the inner 6 x 6) never overlapping. Mixed order, so that a run that is cut leaves a fair rest.
lot -> out/LOT14.json (under a minute); build -> big/CARD/IN14.npz: v [16,128,128], cells, win (block), wind (surface), new (1 = nothing of the block was read before), yx (block y x, crop y x in cells)"""
import sys,os,time,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np; H='LABS/inkphysics'; C_=f'{H}/big/CARD'; LOT=f'{H}/out/LOT14.json'; t=time.time()
def both(si,ok,I_,S,y,x):
    e=np.s_[y*64:y*64+64,x*64:x*64+64]; o=ok[e]; return o,np.where((I_[e]>.6)&(S[e]>.9)&o,1,np.where((S[e]>.9)&(I_[e]<.02)&o,2,0)).astype(np.uint8)
if sys.argv[1]=='lot':
    src=open(f'{H}/code/lists10.py').read(); i=src.index("    import p4s_maps as PM"); j=src.index("    def ground(f):"); body='\n'.join(l[4:] for l in src[i:j].split('\n'))
    def sub(a,b):
        global body; assert body.count(a)==1,(body.count(a),a[:80]); body=body.replace(a,b)
    sub("Vb=np.clip(np.rint(F4.block(cc,int(y),int(x))[:16,32:-32,32:-32]),0,255).astype(np.uint8); ",""); sub("lots(rl,o,16,lambda yy,xx:Vb[:,yy:yy+128,xx:xx+128].copy(),lab,100*si+k,si,'lotP4')","lots(rl,o,16,lab,100*si+k,si,int(y),int(x))"); sub("A[max(0,i_-4):i_+11,max(0,j_-4):j_+11]=0;","A[max(0,i_-4):i_+11,max(0,j_-4):j_+11]=0; READ.append((si,int(y)*1024+int(i_)*16,int(x)*1024+int(j_)*16));"); sub("PL.append((v.astype(np.float32).copy(),m,e,g,si));","READ.append((si,int(y)*1024+y0+24,int(x)*1024+x0+24));"); sub("    print(s,len(cand)","    KEEP[si]=(s,ok,I_,S)\n    print(s,len(cand)"); assert "len(PL)" not in body
    LAB={};KEEP={};READ=[]
    def lots(r,n,most,lab,win,wind,by_,bx_):          # the same draws as in lists10.py; keeps the labels of the crops to check the replay with
        got=[]
        for y,x in r.permutation([(i_,k_) for i_ in range(57) for k_ in range(57)]):
            if len(got)==most: break
            if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-p),abs(x-q))<6 for p,q in got): continue
            got.append((y,x)); LAB.setdefault(win,[]).append(lab[y+1:y+7,x+1:x+7].ravel()); READ.append((wind,by_*1024+int(y)*16,bx_*1024+int(x)*16))
    import bench as BE,feats as FE,rd; from scipy import ndimage as ndi
    Z4=np.load(f'{C_}/IN4.npz'); exec(compile(body,'lists10_P4','exec')); z=np.load(f'{C_}/IN10.npz'); q=z['kind']=='lotP4'; assert set(LAB)==set(z['win'][q].tolist()) and all((np.array(LAB[w])==z['cells'][q][z['win'][q]==w]).all() for w in LAB); re4=int((Z4['kind'][:]=='real').sum()); print(f'replay equals the stored lot of FILED_E10 bit for bit; crops read before {len(READ)} (E9 real {re4}, places {g}, E10 {int(q.sum())})',f'{time.time()-t:.0f}s',flush=True); assert len(READ)==re4+g+int(q.sum())
    r=np.random.default_rng(1414); PK=[]; nw=0
    for si,(s,ok,I_,S) in KEEP.items():
        R=np.array([(a,b) for k,a,b in READ if k==si]); hit=lambda y,x,h=1024:((R[:,0]>y-128)&(R[:,0]<y+h)&(R[:,1]>x-128)&(R[:,1]<x+h)).any(); bl=[]
        for y in range(ok.shape[0]//64):
            for x in range(ok.shape[1]//64):
                o,lab=both(si,ok,I_,S,y,x)
                if o.mean()>.4 and (lab==1).sum()>=40 and (lab==2).sum()>=100: bl.append((bool(hit(y*1024,x*1024)),float(r.random()),y,x))
        bl.sort(); n0=0; took=0
        for old,_,y,x in bl:
            if took==6: break
            o,lab=both(si,ok,I_,S,y,x); got=[]
            for yy,xx in r.permutation([(i_,k_) for i_ in range(57) for k_ in range(57)]):
                if len(got)==6: break
                if o[yy+1:yy+7,xx+1:xx+7].sum()<32 or any(max(abs(yy-p),abs(xx-q_))<6 for p,q_ in got) or hit(y*1024+int(yy)*16,x*1024+int(xx)*16,128): continue
                got.append((int(yy),int(xx)))
            if len(got)<3: continue
            PK.append((si,s,y,x,int(not old),got)); took+=1; n0+=not old
        print(s,f'blocks with both kinds {len(bl)}, of which nothing was read {sum(not b[0] for b in bl)}; taken {took}, untouched before {n0}',flush=True)
    json.dump(PK,open(LOT,'w')); print('LOT',len(PK),'blocks',sum(len(p[5]) for p in PK),'crops',f'{time.time()-t:.0f}s')
else:
    import p4s_maps as PM,feat4 as F4,lab4,cv2; cv2.setNumThreads(1); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); V=[];C=[];W=[];D=[];N=[];YX=[]; last=None
    for w,(si,s,y,x,new,got) in enumerate(json.load(open(LOT))):
        if last!=s: n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; I_,S=lab4.labels(s,*n.shape); ok=PM.er(n)&JU[s]; cc=F4.Cache(s,200); last=s
        o,lab=both(si,ok,I_,S,y,x); Vb=np.clip(np.rint(F4.block(cc,y,x)[:16,32:-32,32:-32]),0,255).astype(np.uint8)
        for yy,xx in got: V.append(Vb[:,yy*16:yy*16+128,xx*16:xx*16+128].copy()); C.append(lab[yy+1:yy+7,xx+1:xx+7].ravel()); W.append(w); D.append(si); N.append(new); YX.append((y,x,yy,xx))
    o=np.random.default_rng(14).permutation(len(V)); g=lambda a:np.array(a)[o]; f=f'{C_}/IN14.npz'; f=f if not os.path.islink(C_) else f'{H}/big/LAY/IN14.npz'; np.savez(f+'.tmp.npz',v=g(V).astype(np.uint8),cells=g(C).astype(np.uint8),win=g(W),wind=g(D),new=g(N),yx=g(YX)); os.replace(f+'.tmp.npz',f); c=g(C); u=g(N)==1; print('stored',f,len(V),'crops; inked cells',int((c==1).sum()),'bare',int((c==2).sum()),'| in blocks untouched before: crops',int(u.sum()),'inked',int((c[u]==1).sum()),f'{time.time()-t:.0f}s')
