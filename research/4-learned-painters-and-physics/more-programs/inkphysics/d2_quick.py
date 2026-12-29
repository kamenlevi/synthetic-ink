"""d2_quick.py SPEC.json: which FORM of ink teaches best on all three scrolls at once? For each recipe of ink.py: made-up strokes on 7 windows of each scroll (its own machine and threshold), mean change of the 42 numbers -> linear rule -> found real ink on ALL its windows (labels opened before: development). Share of what that scroll's own real ink teaches. Results kept in out/D2Q.json."""
import sys,json,os,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,feats as FE,ink,pub,patch as P; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; sp=json.load(open(sys.argv[1])); O=json.load(open(f'{H}/out/D2Q.json')) if os.path.exists(f'{H}/out/D2Q.json') else {}; K9=(('sb',1.0),('s',1.1075),('E',116.),('true',1245.)); t0=time.time()
def scroll(nm):
    c=f'{H}/big/D2/quick_{nm}.npz'
    if not os.path.exists(c):
        D=[]
        if nm=='0139':
            W=json.load(open(f'{H}/out/OPEN_WINDOWS.json'))
            for d in BE.load('a',W,[]): D.append((d['X'],d['ok'],d['ok']&(d['I']>.6)&(d['I']+d['J']>.9),d['ok']&(d['J']>.9)&(d['I']<.02)))
        else:
            for pk in {'0841':['new0841a'],'0009B':['new0009b','new0009b2']}[nm]:
                lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
                for i in range(len(lab)): z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True))[1:-1,1:-1]; I,J=FE.cells(np.asarray(lab[i])); D.append((z['X'],ok,ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02))) if ok.sum()>=200 else None
        sd=np.sqrt(np.mean([BE.level(x,ok)[ok].var(0) for x,ok,_,_ in D],0)); A=[];B=[];wa=[];wb=[];Z3=[]
        for q,(x,ok,a,b) in enumerate(D):
            Z=BE.smooth(BE.level(x,ok,sd),ok); Z3.append(Z[ok][::4])
            if a.sum()<4 or b.sum()<50: continue
            A.append(Z[a]); B.append(Z[b][::2]); wa+=[q]*len(A[-1]); wb+=[q]*len(B[-1])
        np.savez(c,A=np.concatenate(A).astype(np.float32),B=np.concatenate(B).astype(np.float32),wa=wa,wb=wb,C=np.cov(np.concatenate(Z3).T),sd=sd)
    return dict(np.load(c))
S={n:scroll(n) for n in ('0139','0841','0009B')}
for n,s in S.items():
    s['C_']=s['C']+.05*np.trace(s['C'])/42*np.eye(42); s['U']=np.unique(s['wa']); s['ia']=[np.flatnonzero(s['wa']==u) for u in s['U']]; s['ib']=[np.flatnonzero(s['wb']==u) for u in s['U']]; s['m']=np.average([s['A'][a].mean(0)-s['B'][b].mean(0) for a,b in zip(s['ia'],s['ib'])],axis=0,weights=[len(a)**.5 for a in s['ia']])
    def judge(w,s=s): return sum(((lambda a,b:(np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/2/len(b))(s['A'][a]@w,np.sort(s['B'][b]@w))).sum() for a,b in zip(s['ia'],s['ib']))/len(s['wa'])
    s['judge']=judge; s['real']=judge(np.linalg.solve(s['C_'],s['m']))
print('taught by its own real ink:',{n:round(s['real'],4) for n,s in S.items()},f'{time.time()-t0:.0f}s',flush=True); r=np.random.default_rng(3); W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); WI={'0139':json.load(open(f'{H}/out/SPEC2.json'))['_windows'][3::9][:7],'0841':[2,7,12,17,22,27,32],'0009B':[3,21,40,62,85,101,120]}
def stack(n,i):
    if n=='0139': z=np.load(f'{H}/big/L_a/{i}.npz'); return np.asarray(np.load(f'{P.A}/y139{W[i][5]}/v.npy',mmap_mode='r')[W[i][6]]),z,z['X']
    pk='new0841a' if n=='0841' else 'new0009b'; z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); return np.asarray(np.load(f'{A_}/{pk}/v.npy',mmap_mode='r')[i]),z,z['X']
V={}
for nm,par in sp.items():
    if nm in O: continue
    par={k:tuple(x) if isinstance(x,list) else x for k,x in par.items()}; o={}
    for n,s in S.items():
        M={'0139':{},'0841':dict(thr=82.5),'0009B':dict(thr=80.5,K=K9)}[n]; D=[]
        for i in WI[n]:
            if (n,i) not in V: V[n,i]=stack(n,i)
            v,z,X=V[n,i]; m=np.unpackbits(z['m'])[:1<<20].reshape(1024,1024).astype(bool); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True))[1:-1,1:-1]; c=ok&(z['full']>.9)
            if c.sum()<5: continue
            d,_,_=ink.change(v,m,dict(par,**M),seed=int(i)); Y,_=FE.raw(np.where(v>0,np.clip(np.rint(v+d),1,255),0).astype(np.uint8)); D.append((BE.smooth(BE.level(Y,ok,s['sd']),ok)-BE.smooth(BE.level(X,ok,s['sd']),ok))[c])
        d=np.concatenate(D).mean(0); G=np.linalg.inv(s['C_']); cs=lambda a,b:float(a@G@b/np.sqrt((a@G@a)*(b@G@b))); a=s['judge'](G@d); o[n]=[round((a-.5)/(s['real']-.5),3),round(cs(d,s['m']),2),round(float(np.sqrt((d@G@d)/(s['m']@G@s['m']))),2)]+[round(float(x),3) for x in d]
    O[nm]=o; json.dump(O,open(f'{H}/out/D2Q.json','w')); print(f'{nm:30s}','  '.join(f'{n}: {o[n][0]:.2f} (like {o[n][1]:+.2f}, size {o[n][2]:.1f})' for n in o),f' mean {np.mean([o[n][0] for n in o]):.3f}  {time.time()-t0:.0f}s',flush=True)
