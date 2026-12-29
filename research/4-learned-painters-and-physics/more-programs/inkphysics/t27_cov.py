"""The skin's look in the coarse scan, in its own coordinates: covariance of the in-plane pattern between depths -1 .. 5 px below the written face, by wave band; ink less bare (real), and painted less bare for given films laid on ALL bare papyrus 16-60 px from the ink."""
import sys,time; sys.path.insert(0,'code'); import json,numpy as np,patch as P,surf as SF,ink; from scipy import ndimage as ndi
K=np.arange(-1,6); BD=((2.1,4.3),(4.3,8.5),(8.5,17.)); fc=lambda V:SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6))
def look(V,sel,thr=(3.5,9.)):
    """-> for each band: covariance [7,7] over the px of each mask in sel; mean by depth"""
    top,bot=fc(V); ok=(V.min(0)>0)&np.isfinite(top)&(bot<14.5)&(bot-top>thr[0])&(bot-top<thr[1]); b=np.where(ok,bot,3); y,x=np.indices(ok.shape); A=[]
    for k in K: zz=np.clip(b-k,0,len(V)-1.001); i=zz.astype(int); A.append(V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))
    w=lambda a,s:ndi.gaussian_filter(np.where(ok,a,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3); e=ndi.binary_erosion(ok,iterations=1); out=[]
    for u,v in BD: B=np.stack([(w(a,u*.187) if u>2.2 else np.where(ok,a,0))-w(a,v*.187) for a in A]); out.append([(B[:,m&e]@B[:,m&e].T)/max((m&e).sum(),1) for m in sel])
    return np.array(out),np.array([[a[m&ok].mean() for a in A] for m in sel]),[int((m&e).sum()) for m in sel],[float(ok[m].mean()) for m in sel]
FILMS={'even3':dict(mass=3.,vary=0.,edge=0.,depth=-.85),'even12':dict(mass=12.,vary=0.,edge=0.,depth=-1.),'cover':dict(mass=3.,vary=0.,edge=0.,depth=-.85,cover=.2,ownb=(1.25,1.25,1.4,1.3))}
if __name__=='__main__':
    R=json.load(open('out/OPEN_WINDOWS.json')); rng=np.random.default_rng(5); C=[r for r in R if r[7]>.03]; rng.shuffle(C); C=C[:int(sys.argv[1])]; v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; O=[]; t=time.time()
    for n,r in enumerate(C):
        V=np.asarray(v[r[5]][r[6]])[:,96:-96,96:-96].astype(np.float32); b=np.asarray(P.label(r[5],r[6])); dist=ndi.distance_transform_edt(b!=1)[96:-96,96:-96]; b=b[96:-96,96:-96]; I=b==1; B=(b==0)&(dist>16)&(dist<60)
        if I.sum()<5000 or B.sum()<20000: continue
        c,m,nn,sh=look(V,(I,B)); row=dict(real=(c,m,nn,sh)); big=ndi.binary_dilation(B,iterations=4)
        for q,p in FILMS.items(): d,_,_=ink.change(V,big,p,seed=n); row[q]=look(V+d,(B,))[:2]
        O.append(row); print(n,f'{time.time()-t:.0f}s',flush=True)
    import pickle; pickle.dump(O,open('out/COV27.pkl','wb'))
