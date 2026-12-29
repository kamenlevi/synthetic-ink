"""scan2.py SPEC.json [HOSTS]: which FORM of ink do nets that learned REAL ink take for ink? Many recipes for fineink.py, the same few strokes on bare patches; answer less untouched (mean of four small nets), and the grey added in the coarse layers -1 .. 3 px inside the face (real ink: -1.4 -.1 +2.1 +2.1 +2.4). Results are kept (big/SCAN2/<md5 of the recipe>.npz), so a list can grow."""
import sys,os,json,time,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,fineink as FI,mach as M,patch as P,surf as SF,probe as PB,ink; from scipy import ndimage as ndi
H=P.H; sp=json.load(open(sys.argv[1])); HO=[int(k) for k in (sys.argv[2] if len(sys.argv)>2 else '0,3,8,14,21,30').split(',')]; L=json.load(open(f'{H}/out/BARE92.json')); os.makedirs(f'{H}/big/SCAN2',exist_ok=True); t=time.time(); fn=lambda k,j:f'{H}/big/SCAN2/{hashlib.md5(json.dumps(sp[k],sort_keys=True).encode()).hexdigest()[:10]}_{j}.npz'
for j in HO:
    todo=[k for k in sp if not os.path.exists(fn(k,j))]
    if not todo: continue
    z=np.load(f'{H}/big/HOST/{j}.npz')
    if 'bad' in z.files: continue
    d=np.load(M.pf(L[j])); F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; sh=z['sh'][:3]; c_=f'{H}/big/SCAN2/host_{j}.npz'
    if os.path.exists(c_): q=np.load(c_); face,RHO=q['face'],q['RHO'].astype(np.float32)
    else: _,bot=SF.faces(SF.binned(F.astype(np.float32)),68.,54.-sh[0]*9.362/2.399); face=np.kron(bot,np.ones((2,2))).astype(np.float32); RHO=FI.matter2(F)[0]; np.savez(c_,face=face,RHO=RHO.astype(np.float16))
    C=z['C']; c=PB.ask(C); yy,xx=(np.clip(np.round(P.f2c(np.arange(F.shape[a+1])+d['F2at'][a],'F2')-sh[a+1]-d['at'][a]).astype(int),0,175) for a in (0,1)); fc=ink.face(C.astype(np.float32)); ok=np.isfinite(fc); u=np.round(np.where(ok,fc,-99)[None]-np.arange(17)[:,None,None]); O={k:[] for k in todo}
    for v in range(2):
        m=z[f'm{v}']; fu=m.reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
        if fu.sum()<3: continue
        for k in todo: dC=FI.stroke_fast(F,face,RHO,m[np.ix_(yy,xx)],d['at'],d['F2at'],sh,sp[k],1000*j+v); O[k].append(np.concatenate([(PB.ask(np.where(C>0,np.clip(np.rint(C+dC),1,255),0).astype(np.uint8))-c)[:,fu].mean(1),[dC[(u==q)&(m&ok)[None]].mean() for q in (-1,0,1,2,3)]]))
    for k in todo: np.savez(fn(k,j),r=np.array(O[k]))
    print(j,f'{time.time()-t:.0f}s',file=sys.stderr,flush=True)
B=None
for k in sp:
    r=[np.load(fn(k,j))['r'] for j in HO if os.path.exists(fn(k,j))]; r=np.concatenate([x for x in r if len(x)]); a=r[:,:4].mean(1); B=a if B is None else B; d=a-B if len(a)==len(B) else np.zeros(1); print(f'{k:36s} answer {a.mean():+.3f}  less first {d.mean():+.3f} +-{d.std()/max(len(d),1)**.5:.3f}  nets {r[:,:4].mean(0).round(2).tolist()}  grey -1..3 px in: {" ".join("%+.1f"%x for x in r[:,4:].mean(0))}')
