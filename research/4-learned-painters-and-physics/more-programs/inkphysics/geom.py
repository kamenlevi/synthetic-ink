"""geom.py K N: the sheet's plain geometry a cell (share of columns with a sheet, place of both faces, thickness, how much they vary, mass) for the open windows of big/L_a. No label read. -> big/G/<i>.npz"""
import sys,os,time,json,glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,patch as P,surf as SF
k,n=int(sys.argv[1]),int(sys.argv[2]); W=json.load(open(f'{P.H}/out/OPEN_WINDOWS.json')); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; os.makedirs(f'{P.H}/big/G',exist_ok=True); L=sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f'{P.H}/big/L_a/*.npz')); t=time.time(); c=lambda a:a.reshape(64,16,64,16).mean((1,3))
for i in L[k::n]:
    f=f'{P.H}/big/G/{i}.npz'
    if os.path.exists(f): continue
    V=np.asarray(v[W[i][5]][W[i][6]]).astype(np.float32); top,bot=SF.faces(V,78.,7.5,reach=5,blur=(.5,.6,.6)); ok=np.isfinite(top)&(V.min(0)>0); s=c(ok*1.)+1e-3; m=lambda a:c(np.where(ok,a,0))/s; b,q=m(bot),m(top); sb=np.sqrt(np.maximum(m(bot**2)-b*b,0)); st=np.sqrt(np.maximum(m(top**2)-q*q,0)); th=m(bot-top); thin=m((bot-top<3.5)*1.); mass=c(np.clip(V-45,0,None).sum(0)); hole=c((np.clip(V-60,0,None).sum(0)<60)*1.); np.savez(f,G=np.stack([s,b,q,th,sb,st,thin,mass,hole],-1).astype(np.float32))
print('DONE',k,f'{time.time()-t:.0f}s')
