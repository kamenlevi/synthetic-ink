"""lists10.py 0139|P4|join: FRESH PLACES for the test page, never read by epoch 9, chosen BY LOT without labels: 0139: 110 of the open windows it hasn't seen (y139a to d and new139up), 5 crops each; Paris 4: 10 blocks of 1,024 px on each of the eight surfaces, outside every block read before, up to 16 crops each. And the SEAM control on Paris 4's 61 places, built as lab mark's 'RB' (mark/relief.py): bare papyrus whose columns are slid by another bare place's height, 12 px wider than the outline. Labels are only stored beside the crops. -> big/CARD/IN10_<x>.npz, joined IN10.npz (v, cells, win, wind, kind, grp, sc)"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,rd; from scipy import ndimage as ndi
H='LABS/inkphysics'; C_=f'{H}/big/CARD'; sc=sys.argv[1]; t=time.time(); V=[];C=[];W=[];D=[];KI=[];G=[]; Z4=np.load(f'{C_}/IN4.npz') if sc=='P4' else None
def lots(r,n,most,cut,lab,win,wind,kind):
    got=[]
    for y,x in r.permutation([(i,k) for i in range(57) for k in range(57)]):
        if len(got)==most: break
        if n[y+1:y+7,x+1:x+7].sum()<32 or any(max(abs(y-p),abs(x-q))<6 for p,q in got): continue
        got.append((y,x)); V.append(cut(y*16,x*16)); C.append(lab[y+1:y+7,x+1:x+7].ravel()); W.append(win); D.append(wind); KI.append(kind); G.append(-1)
cells=lambda I,J,n:np.where((I>.6)&(I+J>.9)&n,1,np.where((J>.9)&(I<.02)&n,2,0)).astype(np.uint8)
if sc=='join':
    Z=[np.load(f'{C_}/IN10_{s}.npz') for s in ('0139','P4')]; f=f'{C_}/IN10.npz'; np.savez(f+'.tmp.npz',**{k:np.concatenate([z[k] for z in Z]) for k in Z[0].files}); os.replace(f+'.tmp.npz',f); z=np.load(f); print(len(z['v']),dict(zip(*[a.tolist() for a in np.unique(z['kind'],return_counts=True)]))); [print(k,'windows',len(np.unique(z['win'][z['kind']==k])),'windings or surfaces',len(np.unique(z['wind'][z['kind']==k])),'inked cells',int((z['cells'][z['kind']==k]==1).sum())) for k in ('lot0139','lotP4')]; sys.exit()
if sc=='0139':
    O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; q=np.load(f'{C_}/IN.npz'); seen=set(q['grp'][q['kind']=='real'].tolist()); s7=set(np.load(f'{C_}/IN7.npz')['win'].tolist()); r=np.random.default_rng(1010); L=[('y',i) for i in range(len(O)) if os.path.exists(f'{H}/big/L_a/{i}.npz') and i not in seen]+[('u',j) for j in range(len(U)) if j not in s7 and 10000+j not in seen and U[j][0] not in shut]; print(len(L),'open windows unread',flush=True)
    for k in r.permutation(len(L))[:110]:
        a,i=L[k]
        if a=='y': z=np.load(f'{H}/big/L_a/{i}.npz'); n=z['n']>.9; lab=cells(z['I'],z['J'],n); v=rd.win(f'DISK/Prizes/atra9/y139{O[i][5]}/v.npy',O[i][6]); wd=BE.wind(O[i][0]); w=i
        else: I,J=FE.cells(rd.win('DISK/Prizes/atra9/new139up/b0.npy',U[i][0])); n=np.load(f'{H}/big/U/{i}.npz')['n']>.9; lab=cells(I,J,n); v=rd.win('DISK/Prizes/atra9/new139up/v.npy',U[i][0]); wd=U[i][2]; w=10000+i
        lots(r,n,5,lambda y,x:v[:16,y:y+128,x:x+128].copy(),lab,w,wd,'lot0139')
else:
    import p4s_maps as PM,feat4 as F4,lab4,strokes as SK,face2 as F2,loosen as LO,cv2; cv2.setNumThreads(1); r=np.random.default_rng(94); rl=np.random.default_rng(2020); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); JU={k:JU[k] for k in JU.files}; I4={q:Z4[q] for q in Z4.files}; tw={int(g):i for i,g in enumerate(I4['grp']) if I4['name'][i]=='twin'}; g=0; PL=[]; inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3)))
    for si,s in enumerate(PM.SEGS):
        n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; I_,S=lab4.labels(s,*n.shape); ok=PM.er(n)&JU[s]; a,b=ok&(I_>.6)&(S>.9),ok&(S>.9)&(I_<.02); by=[(y,x) for y in range(n.shape[0]//64) for x in range(n.shape[1]//64) if a[y*64:y*64+64,x*64:x*64+64].sum()>=25 and b[y*64:y*64+64,x*64:x*64+64].sum()>=60]; nr=0; cc=F4.Cache(s,200); read=set()
        for q in r.permutation(len(by))[:12]:          # the lot of lists_e9.py again, so that the places come out the same; its blocks are remembered as read
            if nr>=22: break
            y,x=by[q]; A,B=a[y*64:y*64+64,x*64:x*64+64].copy(),b[y*64:y*64+64,x*64:x*64+64]; k=0; read.add((int(y),int(x)))
            for i_,j_ in r.permutation([(u,w) for u in range(0,56,3) for w in range(0,56,3)]):
                e=np.s_[i_+1:i_+7,j_+1:j_+7]
                if A[e].sum()<5 or B[e].sum()<8: continue
                A[max(0,i_-4):i_+11,max(0,j_-4):j_+11]=0; k+=1; nr+=1
                if k==2 or nr>=22: break
        nb=0
        for jb in [q for q in range(64) if str(np.load(f'{H}/big/D2/R7_P4_{q}.npz')['seg'])==s]:
            if nb>=8: break
            y,x=np.load(f'{H}/big/D2/R7_P4_{jb}.npz')['yx']; read.add((int(y),int(x))); Vb=F4.block(cc,int(y),int(x))[:,32:-32,32:-32]; bare=ndi.uniform_filter((ok&(I_==0))[y*64:y*64+64,x*64:x*64+64]*1.,13,mode='constant')>.97; c=np.argwhere(bare)
            if not len(c): continue
            u,w=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (u,w)); v=Vb[:,y0:y0+176,x0:x0+176]; m=np.zeros((176,176),bool); q=SK.one(r,360)>0; a_,b_=q.shape; ya,xa=int(r.integers(max(24,60-a_//2),max(25,116-a_//2))),int(r.integers(max(24,60-b_//2),max(25,116-b_//2))); q=q[:176-ya,:176-xa]; m[ya:ya+q.shape[0],xa:xa+q.shape[1]]=q; e=inner(m)
            if (e==1).sum()<4 or (v.min(0)==0).mean()>.05: continue
            r.integers(1<<30); assert (np.clip(np.rint(v[:16,24:152,24:152]),0,255).astype(np.uint8)==I4['v'][tw[g]]).all() and (e.ravel()==I4['cells'][tw[g]]).all(); PL.append((v.astype(np.float32).copy(),m,e,g,si)); g+=1; nb+=1
        cand=[(y,x) for y in range(n.shape[0]//64) for x in range(n.shape[1]//64) if ok[y*64:y*64+64,x*64:x*64+64].mean()>.4 and (y,x) not in read]; k=0
        for q in rl.permutation(len(cand))[:10]:
            y,x=cand[q]; sl=np.s_[y*64:y*64+64,x*64:x*64+64]; o=ok[sl]; I2,S2=I_[sl],S[sl]; lab=np.where((I2>.6)&(S2>.9)&o,1,np.where((S2>.9)&(I2<.02)&o,2,0)).astype(np.uint8); Vb=np.clip(np.rint(F4.block(cc,int(y),int(x))[:16,32:-32,32:-32]),0,255).astype(np.uint8); lots(rl,o,16,lambda yy,xx:Vb[:,yy:yy+128,xx:xx+128].copy(),lab,100*si+k,si,'lotP4'); k+=1
        print(s,len(cand),'unread blocks,',k,'taken;',nb,'places',f'{time.time()-t:.0f}s',flush=True)
    def ground(f):
        y,x=np.indices(f.shape); N=len(f); A=np.stack([y.ravel()/N,x.ravel()/N,np.ones(N*N)],1); k=np.isfinite(f).ravel(); f=LO.whole(f)
        for _ in range(6): c=np.linalg.lstsq(A[k],f.ravel()[k],rcond=None)[0]; q=f.ravel()-A@c; lim=max(1.,2*np.median(np.abs(q[k]))); k=np.abs(q)<lim
        return cv2.GaussianBlur(cv2.medianBlur(np.clip(f-(A@c).reshape(f.shape),-3,3).astype(np.float32),3),(0,0),.7)
    HT=[ground(F2.half(v,70.)[0]) for v,*_ in PL]
    for k,(v,m,e,g_,si) in enumerate(PL):
        j=next(q for q in range(k+1,k+len(PL)) if PL[q%len(PL)][4]!=si)%len(PL); w=ndi.distance_transform_edt(~m)<=12; so=ndi.gaussian_filter(w.astype(np.float32),1.5); V.append(np.clip(np.rint(LO.slid(v,so*(HT[j]-HT[k]))),0,255).astype(np.uint8)[:16,24:152,24:152]); C.append(e.astype(np.uint8).ravel()); W.append(-1); D.append(si); KI.append('seam'); G.append(g_)
    print('seam on',len(PL),'places; mean slide',round(float(np.mean([np.abs(HT[k]-HT[k-9]).mean() for k in range(len(HT))])),2),'layers',flush=True)
np.savez(f'{C_}/IN10_{sc}.npz',v=np.array(V,np.uint8),cells=np.array(C,np.uint8),win=np.array(W),wind=np.array(D),kind=np.array(KI),grp=np.array(G),sc=np.array([sc]*len(V))); print(sc,len(V),'windows',f'{time.time()-t:.0f}s')
