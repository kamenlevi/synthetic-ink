"""t57_teach.py real | made SPEC.json: A QUICK MEASURE OF WHAT AN INK TEACHES A PICTURE NET. Inner numbers (4 nets x 64 a cell) of small pixel nets, two taught on real ink, two on recipe 2. Lesson as for the linear rule: mean change by made ink (made less bare twin on the 87 bare host patches), weighed by the spread of bare papyrus -> a rule; judged on real ink of open windows no lot of these nets held; share of what the same kind of rule brings when real ink teaches it (other half of the windows).
 SPEC: name -> {'set': folder of ready stacks} or a recipe for ink.py (coarse stack only, 'mach' left out = 0139)."""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,torch,net as NN,patch as P,bench as BE,ink; import torch.nn.functional as F; from scipy import ndimage as ndi
torch.set_num_threads(1); H=P.H; NAMES=['real_1','real_2','calc2_1','calc2_2']; NET=[]
for s in NAMES: n=NN.Net(); n.load_state_dict(torch.load(f'{H}/big/N/net_{s}.pt')); n.eval(); NET.append(n)
def inner(n,x): x=F.avg_pool2d(x,2); x=F.avg_pool2d(n.a(x),2); x=F.avg_pool2d(n.b(x),2); return F.avg_pool2d(n.c(x),2)
def tiles(V,off): return NN.norm(torch.from_numpy(np.stack([V[:,a:a+128,b:b+128] for a,b in off]).astype(np.float32)))
OFF=[(a,b) for a in (0,48) for b in (0,48)]
def patchphi(V):
    """[17,176,176] -> [11,0]: inner numbers of the cells, from four crops"""
    o=np.zeros((256,11,11),np.float32); k=np.zeros((11,11)); x=tiles(V,OFF)
    with torch.inference_mode(): z=torch.cat([inner(n,x) for n in NET],1).numpy()
    for i,(a,b) in enumerate(OFF): s=np.s_[a//16+1:a//16+7,b//16+1:b//16+7]; o[(slice(None),)+s]+=z[i,:,1:7,1:7]; k[s]+=1
    return (o/np.maximum(k,1)).transpose(1,2,0)
f_=f'{H}/big/N/teach_real.npz'
if sys.argv[1]=='real':
    src=open(f'{H}/code/net_open.py').read().split("for name in sys.argv[1:]:")[0]; exec(src.replace('import sys,os,json;','import sys,os,json;')); A=[];B=[];wa=[];wb=[];GA=[];GB=[]; import habit as HA; r=np.random.default_rng(4); t=time.time()
    for q,i in enumerate(idx[::int(sys.argv[2]) if len(sys.argv)>2 else 1]):
        V=np.asarray(v[W[i][5]][W[i][6]]); a,b=Z[i]; Pd=np.pad(V,((0,0),(16,112),(16,112)),mode='reflect'); T=[(y,x) for y in range(0,1024,96) for x in range(0,1024,96)]; o=np.zeros((256,66,66),np.float32); T=[(y,x) for y,x in T if a[y//16:y//16+6,x//16:x//16+6].any() or r.random()<.25]; have=np.zeros((66,66),bool)
        for k in range(0,len(T),8):
            with torch.inference_mode(): z=torch.cat([inner(n,tiles(Pd,T[k:k+8])) for n in NET],1).numpy()
            for (y,x),c in zip(T[k:k+8],z): h,w=o[:,y//16:y//16+6,x//16:x//16+6].shape[1:]; o[:,y//16:y//16+6,x//16:x//16+6]=c[:,1:1+h,1:1+w]; have[y//16:y//16+6,x//16:x//16+6]=1
        a,b=a&have[:64,:64],b&have[:64,:64]
        if a.sum()<8 or b.sum()<60: continue
        pa,pb=np.argwhere(a),np.argwhere(b); pa=pa[r.permutation(len(pa))[:150]]; pb=pb[r.permutation(len(pb))[:400]]; A.append(o[:,pa[:,0],pa[:,1]].T); B.append(o[:,pb[:,0],pb[:,1]].T); wa+=[q]*len(pa); wb+=[q]*len(pb); g=np.load(f'{H}/big/G/{i}.npz')['G']; ok_=np.load(f'{H}/big/L_a/{i}.npz')['n']>.9; g=BE.smooth(g-g[ok_].mean(0),ok_)[...,HA.USE]; g=g-g[b].mean(0); GA.append(g[pa[:,0],pa[:,1]]); GB.append(g[pb[:,0],pb[:,1]])
    np.savez(f_,A=np.concatenate(A),B=np.concatenate(B),wa=wa,wb=wb,GA=np.concatenate(GA),GB=np.concatenate(GB)); print(len(A),'windows',len(wa),'inked and',len(wb),'bare cells',f'{time.time()-t:.0f}s'); sys.exit()
z=np.load(f_); A,B,wa,wb=z['A'],z['B'],z['wa'],z['wb']; U=np.unique(wa)
for u in U: m=B[wb==u].mean(0); A[wa==u]-=m; B[wb==u]-=m
C=np.cov(B.T); C=C+.02*np.trace(C)/len(C)*np.eye(len(C)); den=np.array([(wa==u).sum() for u in U])
def judge(w): return np.array([(lambda a,b:((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))/2/len(b)).sum())(A[wa==u]@w,np.sort(B[wb==u]@w)) for u in U])
R=np.zeros(len(U))
for h in (0,1): tr=np.isin(wa,U[h::2]); R[1-h::2]=judge(np.linalg.solve(C,A[tr].mean(0)))[1-h::2]
rn=np.random.default_rng(1); J=[rn.integers(0,len(U),len(U)) for _ in range(1000)]; real=R.sum()/den.sum(); rl=A.mean(0); print(f'{len(U)} windows; taught by REAL ink {real:.4f}'); cs=lambda a,b:float(a@np.linalg.solve(C,b)/np.sqrt((a@np.linalg.solve(C,a))*(b@np.linalg.solve(C,b)))); sp=json.load(open(sys.argv[2])); L=[f for f in sorted(os.listdir(f'{H}/big/HOST')) if f.endswith('.npz')]; L=L[::int(sys.argv[3])] if len(sys.argv)>3 else L; t=time.time(); base={}
import habit as HA; gs=z['GB'].std(0); wh,_=HA.weights(z['GB']/gs-(z['GB']/gs).mean(0),np.array([.25,-.22,.19,-.17])); PL=(wh[:,None]*B).mean(0)-B.mean(0); s_=judge(np.linalg.solve(C,PL)); print(f'shape of real ink\'s places here {(z["GA"]/gs).mean(0).round(2).tolist()}; THE PLACE ALONE (four shape numbers, no ink) teaches {(s_.sum()/den.sum()-.5)/(real-.5):.2f} of real, like real ink\'s mark {cs(PL,rl):+.2f}, size {np.sqrt((PL@np.linalg.solve(C,PL))/(rl@np.linalg.solve(C,rl))):.2f}')
for nm,par in sp.items():
    D=[]
    for f in L:
        g=f'{H}/big/{par["set"]}/{f}' if 'set' in par else f'{H}/big/HOST/{f}'
        if not os.path.exists(g): continue
        z=np.load(g)
        if 'bad' in z.files: continue
        tw=z['C']; key=(f,'set' in par and par['set'].startswith('HOST5'))
        for v in range(3 if 'set' in par else 2):
            m=z[f'm{v}']; fu=m.reshape(11,16,11,16).mean((1,3))>.9; fu[[0,-1]]=0; fu[:,[0,-1]]=0
            if fu.sum()<3: continue
            if f'T{v}' in z.files: b=patchphi(z[f'T{v}'])
            else:
                if key not in base: base[key]=patchphi(tw)
                b=base[key]
            V=z[f'V{v}'] if 'set' in par else ink.paint(tw,m,{k:tuple(x) if isinstance(x,list) else x for k,x in par.items()},abs(hash((f,v)))%9999); D.append((patchphi(V)-b)[fu])
    D=np.concatenate(D); d=D.mean(0); s=judge(np.linalg.solve(C,d)); sh=[(s[i].sum()/den[i].sum()-.5)/(R[i].sum()/den[i].sum()-.5) for i in J]; print(f'{nm:34s} {len(D):5d} cells: teaches {s.sum()/den.sum():.4f} = {(s.sum()/den.sum()-.5)/(real-.5):.2f} of real [{np.percentile(sh,2.5):.2f}, {np.percentile(sh,97.5):.2f}]; its mark like real ink\'s {cs(d,rl):+.2f}, size {np.sqrt((d@np.linalg.solve(C,d))/(rl@np.linalg.solve(C,rl))):.2f}',flush=True)
    for k in (1.,2.): q=d/np.sqrt((d@np.linalg.solve(C,d))/(rl@np.linalg.solve(C,rl)))*.8+k*PL; s=judge(np.linalg.solve(C,q)); sh=[(s[i].sum()/den[i].sum()-.5)/(R[i].sum()/den[i].sum()-.5) for i in J]; print(f'      + place x {k:.0f} (ink at .8 of real size): {(s.sum()/den.sum()-.5)/(real-.5):.2f} [{np.percentile(sh,2.5):.2f}, {np.percentile(sh,97.5):.2f}], like {cs(q,rl):+.2f}',flush=True)
