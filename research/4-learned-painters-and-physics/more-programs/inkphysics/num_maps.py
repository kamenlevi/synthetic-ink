"""num_maps.py PART: the net on the 42 numbers for test D3, taught on the OPEN half, and its maps of both sets of windows (up = D1b's 150, opened before; sNN = the NN shut ones, features only). No label of the NN is touched. PART few | some | all: real ink, lots of out/LOTS_D3.json, two starts each; calc: four nets on recipe 2; other: four on recipe 1 with the film on the OTHER face; shuf: four on recipe 2 with stroke and twin exchanged by lot -> big/N/<set>_num_<part>_<lot>_<start>.npy"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,numnet as NN; from scipy import ndimage as ndi
H=P.H; part=sys.argv[1]; t0=time.time(); sd=np.load(f'{H}/out/LOOK_a.npz')['sd']; N={}
if part in ('few','some','all','other'):
    W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); D=BE.load('a',W,['x_other'] if part=='other' else []); bare=lambda d:d['ok']&(d['J']>.9)&(d['I']<.02); real=lambda d:d['ok']&(d['I']>.6)&(d['I']+d['J']>.9); r3=np.random.default_rng(77)
    for d in D: d['Zu']=BE.level(d['X'],d['ok'],sd); b=bare(d); d['b_']=b&(r3.random(b.shape)<.12)
if part in ('few','some','all'):
    U={d['i']:d for d in D if real(d).sum()>8 and d['b_'].sum()>5}; A=lambda i:NN.around(U[i]['Zu'],U[i]['ok'],real(U[i])); B=lambda i:NN.around(U[i]['Zu'],U[i]['ok'],U[i]['b_']); L=[list(U)]*2 if part=='all' else [[i for i in q['windows'] if i in U] for q in json.load(open(f'{H}/out/LOTS_D3.json'))['1440' if part=='few' else '5414']]; ep={'few':24,'some':12,'all':6}[part]; ca={}
    for s,q in enumerate(L):
        a,b=ca.setdefault(tuple(q),(np.concatenate([A(i) for i in q]),np.concatenate([B(i) for i in q])))
        for k in (0,1): N[f'{part}_{s}_{k}']=NN.teach(a,b,100*k+s,ep=ep)
elif part=='other':
    made=lambda d:d['ok']&(d['full']>.9)&(d['M']['x_other']>.3*np.median(d['M']['x_other'][d['full']>.9])); tq=[d for d in D if 'x_other' in d['Y'] and made(d).any()]; p,q=np.concatenate([NN.around(BE.level(d['Y']['x_other'],d['ok'],sd),d['ok'],made(d)) for d in tq]),np.concatenate([NN.around(d['Zu'],d['ok'],made(d)) for d in tq])
    for k in range(4): N[f'other_0_{k}']=NN.teach(p,q,50+k)
else:
    HM=np.load(f'{H}/out/HOSTMEAN.npz'); p=[];q=[]
    for f in sorted(os.listdir(f'{H}/big/HOST')):
        z=np.load(f'{H}/big/HOST/{f}')
        if 'bad' in z.files: continue
        mw=HM[str(int(z['win']))]; g=np.ones((11,11),bool); a=np.clip((z['X']-mw)/sd,-3,3)
        for v in range(3):
            fu=z[f'm{v}'].reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
            if fu.any(): p.append(NN.around(np.clip((z[f'Y{v}']-mw)/sd,-3,3),g,fu)); q.append(NN.around(a,g,fu))
    p,q=np.concatenate(p),np.concatenate(q)
    for k in range(4):
        if part=='shuf': x=np.random.default_rng(k).random(len(p))<.5; N[f'shuf_0_{k}']=NN.teach(np.where(x[:,None],p,q),np.where(x[:,None],q,p),50+k)
        else: N[f'calc_0_{k}']=NN.teach(p,q,50+k)
for st,fo in (('up','U'),('sNN','UNN')):
    n=len([f for f in os.listdir(f'{H}/big/{fo}') if f.endswith('.npz')]); O={k:np.zeros((n,64,64),np.float32) for k in N}
    for j in range(n):
        z=np.load(f'{H}/big/{fo}/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
        if ok.sum()<200: continue
        X=NN.around(BE.level(z['X'],ok,sd),ok,ok)
        for k,m in N.items(): O[k][j][ok]=NN.say(m,X)
    for k,o in O.items(): np.save(f'{H}/big/N/{st}_num_{k}.npy',o)
print(part,len(N),'nets',f'{time.time()-t0:.0f}s')
