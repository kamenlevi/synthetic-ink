"""loud19.py: ONLY A COUNT OF PLACES, no rule is tried: how many NATURAL FALSE MARKS (bare papyrus the net likes as much as real strokes, and as large) do the stored numbers hold? Cells of 16 px. Real stroke = connected inked cells (3 or more) of a crop, loudness = mean log odds as they come. False mark = connected bare cells (3 or more), none touching an inked or unsure cell, each cell at least as loud as the 25 % (10 %) quantile of real inked cells. (1) the FINAL net's stored crops of 0139 (inner numbers there), (2) lab faint's stored answers of the final net on 0139 (answers only, no inner numbers), (3) epoch 9 on 0139 and Paris 4, picked and by lot (inner numbers there)."""
import sys,glob; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J,json,os; from scipy import ndimage as ndi
C_=J.C_; E=np.ones((3,3),int)
def marks(G,C,t,least=3):
    """G, C [n,6,6] -> list of (crop, size, mean loudness) of false marks"""
    o=[]
    for i in range(len(G)):
        bare=(C[i]==2)&~ndi.binary_dilation(C[i]==1,E)&(G[i]>=t); l,k=ndi.label(bare,E)
        o+=[(i,int((l==a).sum()),float(G[i][l==a].mean())) for a in range(1,k+1) if (l==a).sum()>=least]
    return o
def real(G,C,least=3):
    o=[]
    for i in range(len(G)): l,k=ndi.label(C[i]==1,E); o+=[(i,int((l==a).sum()),float(G[i][l==a].mean())) for a in range(1,k+1) if (l==a).sum()>=least]
    return o
def say(lab,G,C,win,wind):
    G=G.reshape(-1,6,6); C=C.reshape(-1,6,6); ink=G[C==1]; bare=G[C==2]; R=real(G,C); t25,t10=np.quantile(ink,.25),np.quantile(ink,.10); print(f'{lab}: {len(G)} crops; inked cells {len(ink)}, bare {len(bare)}; real strokes {len(R)}, size {np.median([r[1] for r in R]):.0f} cells, loudness {np.median([r[2] for r in R]):+.2f}; bare cells as loud as the 25 % quantile of ink ({t25:+.2f}): {(bare>=t25).mean():.4f}')
    for nm,t in (('25 %',t25),('10 %',t10)): F=marks(G,C,t); print(f'   false marks over the {nm} quantile: {len(F)} on {len({win[f[0]] for f in F})} windows, {len({wind[f[0]] for f in F})} windings; sizes {sorted([f[1] for f in F],reverse=True)[:12]}')
D=J.load('0139',''); k=(D['kind']=='real')|np.isin(D['name'],('twin','mbare','skintwin')); say('(1) FINAL net, 0139, stored with inner numbers',D['G'][k],np.where((D['kind'][k]!='real')[:,None],2,D['cel'][k]),np.where(D['kind'][k]=='real',D['grp'][k],-1-D['grp'][k]),D['wind'][k])
T='DISK/Prizes/faint/'; import bench as BE; LE={16,17,28,29,35,39,40,41,43,44,45,46}; W=json.load(open(f'{J.H}/out/OPEN_WINDOWS.json')); key={(q[5],q[6]):i for i,q in enumerate(W)}; G=[];C=[];wn=[];wd=[]
for a,m in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
    if not os.path.exists(T+m+'.npz'): print('missing',m); continue
    z=np.load(T+m+'.npz'); w,M,pk=z['w'],z['m'],str(z['pack'])[-1]; P=np.load(T+a+'.npz')['p']; P=P[:322] if m=='r3_y139b_m' else P[322:] if m=='r3_y139c_m' else P
    for i in range(len(w)):
        q=key.get((pk,int(w[i])))
        if q is None or BE.wind(W[q][0]) in LE: continue
        b=lambda x:x.reshape(6,16,6,16).mean((1,3)); p=np.clip(P[i],1e-5,1-1e-5); I=b(((M[i]==1)|(M[i]==2))*1.); B=b((M[i]==0)*1.); G.append(b(np.log(p/(1-p)))); C.append(np.where(I>.6,1,np.where(B>.98,2,0))); wn.append(q); wd.append(BE.wind(W[q][0]))
if G: say('(2) FINAL net, 0139, lab faint\'s crops, answers only',np.array(G),np.array(C),wn,wd)
z=np.load(f'{C_}/IN10.npz'); O=[np.load(f) for f in sorted(glob.glob(f'{C_}/OUT10e9_[0-9]*.npz'),key=lambda f:int(f.split('_')[-1][:-4]))]; ix=np.concatenate([o['i'] for o in O]); g=np.concatenate([o['logit'] for o in O]).astype(float)
for sc in ('0139','P4'): k=z['kind'][ix]=='lot'+sc; say(f'(3) epoch 9, {sc}, by lot (second turn)',g[k],z['cells'][ix][k],z['win'][ix][k],z['wind'][ix][k])
D=J.load('0139','e9'); l=D['lot']; say('(3) epoch 9, 0139, by lot (first turn)',l['G'],l['cel'],l['win'],l['wind'])
