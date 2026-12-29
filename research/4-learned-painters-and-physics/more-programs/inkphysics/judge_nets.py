"""judge_nets.py [prefix ..]: all small picture nets with stored maps, by kind (name without its last number), on the 60 open windows and on D1b's 133 (labels opened before: development). Count as ever (inked cell above bare cell of its window); share of what the real nets bring; and LESS THE PLACE-ONLY CONTROL (h_place; g_nh_place in the older jobs): what the ink itself adds. Also each kind's maps averaged and added to the real nets'."""
import sys,json,glob,os,re; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,patch as P,feats as FE; from scipy import ndimage as ndi
H=P.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); rk=lambda m:(m-np.median(m))/(np.percentile(m,84)-np.percentile(m,16)+1e-6)
def cells(st):
    o=[]
    if st=='open':
        for i in json.load(open(f'{H}/big/CARD/open.json')): z=np.load(f'{H}/big/L_a/{i}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True))[1:-1,1:-1]; o.append((ok&(z['I']>.6)&(z['I']+z['J']>.9),ok&(z['J']>.9)&(z['I']<.02),W[i][0]))
    else:
        L=json.load(open(f'{H}/out/UP_LIST.json')); b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r')
        for j,l in enumerate(L): z=np.load(f'{H}/big/U/{j}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True))[1:-1,1:-1]; I,J=FE.cells(np.asarray(b0[l[0]])); o.append((ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02),l[1]))
    return o
for st in ('open','up'):
    C=cells(st); u=[j for j,(a,b,_) in enumerate(C) if a.sum()>=4 and b.sum()>=50]; den=np.array([C[j][0].sum() for j in u],float); g=np.unique([C[j][2] for j in u],return_inverse=True)[1]; G=[np.flatnonzero(g==k) for k in range(g.max()+1)]; r=np.random.default_rng(0); n=len(u); I=[r.integers(0,n,n) for _ in range(2000)]; K={}
    for f in sorted(glob.glob(f'{H}/big/N/{st}_*.npy')): m=re.match(rf'{st}_(.+)_(\d)\.npy',os.path.basename(f)); (K.setdefault(m.group(1),[]).append(f) if m and 'num' not in f and 'realb' not in f else 0)
    if len(sys.argv)>1: K={k:v for k,v in K.items() if k=='real' or any(k.startswith(p) for p in sys.argv[1:])}
    if not any(k!='real' for k in K): print(f'{st}: nothing to judge'); continue
    S={k:[] for k in K}; E={k:[] for k in K}; M={k:[np.load(f) for f in v] for k,v in K.items()}; one={k:np.array([[BE.auc_w(m[j],C[j][0],C[j][1]).sum() for j in u] for m in v]) for k,v in M.items()}; ens={k:[rk(np.mean([rk(m[j]) for m in v],0)) for j in u] for k,v in M.items()}; val=lambda q,i=slice(None):q[i].sum()/den[i].sum(); base=one['real'].mean(0); er=np.array([BE.auc_w(ens['real'][q],C[j][0],C[j][1]).sum() for q,j in enumerate(u)]); print(f'\n{st}: {n} windows, {int(den.sum())} inked cells, {len(G)} windings; {len(M["real"])} real nets {val(base):.4f}, their maps averaged {val(er):.4f}'); pk=next((k for k in ('h_place','g_nh_place') if k in one),None); pl=one[pk].mean(0) if pk else None; print(f'{"kind":14s} nets  one net  share of real [95 %]   | less place-only [95 %]    | maps averaged | real nets + .25 of it, gain [95 %]')
    for k in sorted(K,key=lambda k:-val(one[k].mean(0))):
        q=one[k].mean(0); s=[(val(q,i)-.5)/(val(base,i)-.5) for i in I]; e=np.array([BE.auc_w(ens[k][x],C[j][0],C[j][1]).sum() for x,j in enumerate(u)]); a=np.array([BE.auc_w(ens['real'][x]+.25*ens[k][x],C[j][0],C[j][1]).sum() for x,j in enumerate(u)]); d=[val(a,i)-val(er,i) for i in I]; t=f'{val(q)-val(pl):+.4f} [{np.percentile([val(q,i)-val(pl,i) for i in I],2.5):+.4f}, {np.percentile([val(q,i)-val(pl,i) for i in I],97.5):+.4f}]' if pl is not None else '-'; print(f'{k:14s} {len(K[k])}    {val(q):.4f}   {(val(q)-.5)/(val(base)-.5):.2f} [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}]      | {t:30s}| {val(e):.4f}        | {val(a)-val(er):+.4f} [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]')
