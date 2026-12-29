"""lists5.py 0139|P4|join: more strokes for epoch 9, ONE frozen recipe set for both strange scrolls, at the SAME places as IN.npz (110 places of 0139) and IN4.npz (61 of Paris 4), every twin checked bit for bit. INK, four kinds that a stranger may have, equal numbers: film = SPEC_R7 (thin film in the face, all unknowns by lot) | smooth = smooth patches that hide the fibres (INK_NOFINE) | light = light film (mass 5 to 20) on a loosened surface (share .1 to .5, after lab mark's correction) | thick = thick cracked ink on the sheet. NOUGHTS, equal numbers: rough = no ink, the papyrus' own fine pattern 15 % stronger | roll = no ink, the loosening slide moved aside by 9 px so that it follows nothing. RIVAL: blur = the film through a plain blur instead of the scan's response. Paris 4 has thin (= film), thick and rough in IN4 already. -> big/CARD/IN5_<scroll>.npz, joined big/CARD/IN5.npz (sc = scroll)"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,ink,strokes as SK,face2 as F2,bench as BE,feats as FE,rd; from scipy import ndimage as ndi
H='LABS/inkphysics'; sc=sys.argv[1]; WH=tuple(sys.argv[2:]) if sc!='join' else (); more='x' if WH else ''; t=time.time(); cut=np.s_[:,24:152,24:152]
if sc=='join':
    Z=[np.load(f'{H}/big/CARD/IN5_{s}.npz') for s in ('0139','P4')]+[np.load(f'{H}/big/CARD/IN5x_{s}.npz') for s in ('0139','P4') if os.path.exists(f'{H}/big/CARD/IN5x_{s}.npz')]; f=f'{H}/big/CARD/IN5.npz'; np.savez(f+'.tmp.npz',**{k:np.concatenate([z[k] for z in Z]) for k in Z[0].files}); os.replace(f+'.tmp.npz',f); z=np.load(f); print(len(z['v']),dict(zip(*np.unique([a+' '+b for a,b in zip(z['sc'],z['name'])],return_counts=True)))); sys.exit()
tup=lambda p:{k:tuple(x) if isinstance(x,list) else x for k,x in p.items()}; base=tup(json.load(open(f'{H}/out/SPEC_R7.json'))['stranger'][0]); NF=tup(json.load(open(f'{H}/out/INK_NOFINE.json'))); g_=np.zeros((15,15,15),np.float32); g_[7,7,7]=1; BL=ndi.gaussian_filter(g_,1.05).astype(np.float32); BL/=BL.sum(); X=[];C=[];G=[];NM=[]; inner=lambda m:(lambda s:np.where(s>.9,1,np.where(s==0,2,0)))(m[40:136,40:136].reshape(6,16,6,16).mean((1,3)))
def arms(v,m,e,g,sd,scan,thr,which):
    m=m.astype(np.float32); half=F2.half(v,thr)[0]; kn=scan.get('K','physics'); ink.kern(kn,7); own=ink._K[kn,7]; pt=lambda par,f:np.where(v>0,np.clip(np.rint(v+ink.change(v,m,dict(par,**scan),sd,f=f.astype(np.float32))[0]),1,255),0); o=ndi.gaussian_filter(m,1.5)
    for nm in which:
        if nm=='film': q=pt(base,half+.5)
        elif nm=='smooth': q=pt(NF,half)
        elif nm=='light': q=pt(dict(base,massrange=(5,20),looserange=(.1,.5)),half+.5)
        elif nm=='thick': q=pt(dict(base,soakrange=(),soak=1.4,platep=1.),ink.face(v,thr)+3.5)
        elif nm=='flat': q=pt(dict(NF,mass=0.),half)          # smooth without any matter: only the pattern round the face is weakened
        elif nm=='rough': q=np.clip(np.rint(v+.15*o*(v-ndi.gaussian_filter(v,(0,3,3)))),0,255)
        elif nm=='roll': q=pt(dict(base,looserange=(.37,1.1),looseroll=9,mass=0.,massrange=(),plate=0.,platep=1.),half+.5)
        elif nm=='blur': ink._K[kn,7]=BL; q=pt(base,half+.5); ink._K[kn,7]=own
        X.append(q[cut][:16].astype(np.uint8)); C.append(e.astype(np.uint8).ravel()); G.append(g); NM.append(nm)
if sc=='0139':
    import patch as P; LEARNED={16,17,28,29,35,39,40,41,43,44,45,46}; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); r=np.random.default_rng(61); nX=0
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
    def stroke():
        m=np.zeros((176,176),bool); q=SK.one(r,360)>0; a,b=q.shape; y,x=int(r.integers(max(24,60-a//2),max(25,116-a//2))),int(r.integers(max(24,60-b//2),max(25,116-b//2))); q=q[:176-y,:176-x]; m[y:y+q.shape[0],x:x+q.shape[1]]=q; return m
    I=np.load(f'{H}/big/CARD/IN.npz'); I={q:I[q] for q in I.files}; tw={int(g):i for i,g in enumerate(I['grp']) if I['kind'][i]=='made' and I['name'][i]=='twin'}; MP=json.load(open(f'{H}/out/MADE_PLACES.json')); g=0
    for i in np.tile(r.permutation(L),4):
        if g>=110: break
        z=np.load(f'{H}/big/L_a/{i}.npz'); bare=(z['J']>.9)&(z['I']<.02)&(z['n']>.9); far=~ndi.maximum_filter((z['I']>0)|(z['I']+z['J']<.3),11,mode='constant',cval=True); c=np.argwhere((ndi.uniform_filter(bare*1.,11,mode='constant')>.9)&far)
        if not len(c): continue
        y,x=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (y,x)); w=rd.win(f'{P.A}/y139{W[i][5]}/v.npy',W[i][6]); V=w[:,y0:y0+176,x0:x0+176].copy(); m=stroke(); e=inner(m)
        if (e==1).sum()<4 or (V.min(0)==0).mean()>.05: continue
        s=int(r.integers(1<<30)); assert (V[:16,24:152,24:152]==I['v'][tw[g]]).all() and (e.ravel()==I['cells'][tw[g]]).all() and MP[g]==i; arms(V.astype(np.float32),m,e,g,s,dict(thr=78.),78.,WH or ('film','smooth','light','thick','rough','roll','blur')); g+=1
        if g%25==0: print(g,'places',f'{time.time()-t:.0f}s',flush=True)
else:
    import p4s_maps as PM,feat4 as F4,lab4; r=np.random.default_rng(94); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); JU={k:JU[k] for k in JU.files}; I=np.load(f'{H}/big/CARD/IN4.npz'); I={q:I[q] for q in I.files}; tw={int(g):i for i,g in enumerate(I['grp']) if I['name'][i]=='twin'}; P4=dict(thr=70.,K='p4',air=42.); g=0
    for si,s in enumerate(PM.SEGS):
        n=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz')['n']; I_,S=lab4.labels(s,*n.shape); ok=PM.er(n)&JU[s]; a,b=ok&(I_>.6)&(S>.9),ok&(S>.9)&(I_<.02); by=[(y,x) for y in range(n.shape[0]//64) for x in range(n.shape[1]//64) if a[y*64:y*64+64,x*64:x*64+64].sum()>=25 and b[y*64:y*64+64,x*64:x*64+64].sum()>=60]; nr=0; cc=F4.Cache(s,200)
        for q in r.permutation(len(by))[:12]:          # the real crops of IN4 are only counted, so that the lot runs as in lists_e9.py
            if nr>=22: break
            y,x=by[q]; A,B=a[y*64:y*64+64,x*64:x*64+64].copy(),b[y*64:y*64+64,x*64:x*64+64]; k=0
            for i_,j_ in r.permutation([(u,w) for u in range(0,56,3) for w in range(0,56,3)]):
                e=np.s_[i_+1:i_+7,j_+1:j_+7]
                if A[e].sum()<5 or B[e].sum()<8: continue
                A[max(0,i_-4):i_+11,max(0,j_-4):j_+11]=0; k+=1; nr+=1
                if k==2 or nr>=22: break
        nb=0
        for jb in [q for q in range(64) if str(np.load(f'{H}/big/D2/R7_P4_{q}.npz')['seg'])==s]:
            if nb>=8: break
            y,x=np.load(f'{H}/big/D2/R7_P4_{jb}.npz')['yx']; V=F4.block(cc,int(y),int(x))[:,32:-32,32:-32]; bare=ndi.uniform_filter((ok&(I_==0))[y*64:y*64+64,x*64:x*64+64]*1.,13,mode='constant')>.97; c=np.argwhere(bare)
            if not len(c): continue
            u,w=c[r.integers(len(c))]; y0,x0=(int(np.clip(k*16+8-88,0,848))//16*16 for k in (u,w)); v=V[:,y0:y0+176,x0:x0+176]; m=np.zeros((176,176),bool); q=SK.one(r,360)>0; a_,b_=q.shape; ya,xa=int(r.integers(max(24,60-a_//2),max(25,116-a_//2))),int(r.integers(max(24,60-b_//2),max(25,116-b_//2))); q=q[:176-ya,:176-xa]; m[ya:ya+q.shape[0],xa:xa+q.shape[1]]=q; e=inner(m)
            if (e==1).sum()<4 or (v.min(0)==0).mean()>.05: continue
            sd=int(r.integers(1<<30)); assert (np.clip(np.rint(v[cut][:16]),0,255).astype(np.uint8)==I['v'][tw[g]]).all() and (e.ravel()==I['cells'][tw[g]]).all(); arms(v.astype(np.float32).copy(),m,e,g,sd,P4,70.,WH or ('smooth','light','roll','blur')); g+=1; nb+=1
        print(s,nb,'places',f'{time.time()-t:.0f}s',flush=True)
np.savez(f'{H}/big/CARD/IN5{more}_{sc}.npz',v=np.array(X),cells=np.array(C),kind=np.array(['made']*len(X)),grp=np.array(G),name=np.array(NM),sc=np.array([sc]*len(X))); d=lambda nm:float(np.mean([(X[i][:, :, :].astype(float)).mean() for i in range(len(X)) if NM[i]==nm])); print(sc,len(X),'windows,',g,'places; all twins equal; mean grey a kind',{k:round(d(k),2) for k in dict.fromkeys(NM)},f'{time.time()-t:.0f}s')
