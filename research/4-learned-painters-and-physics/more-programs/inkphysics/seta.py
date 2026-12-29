"""seta.py : PLACES ONLY, no label file is opened: which of my Paris 4 crops, blocks and judged tiles lie in SET A, the some windows closed since 21 Dec (the checker, 26 Dec 03:48; names in checks/work/ext2c/LIST_9df.json, window P4_SURFACE_i_j = 1,024 px from (i*1152, j*1152)). A crop's place is found by its greys alone: the mean grey of its 8 x 8 cells of 16 px, layer by layer, against LAYOUT's stored numbers of the scan (F_<surface>.npz, 'grey' columns)."""
import json,sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np; H='LABS/inkphysics'; SEGS=['PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE']
A=[tuple([q.split('_')[1]]+[int(x) for x in q.split('_')[2:]]) for q in json.load(open('LABS/checks/work/ext2c/LIST_9df.json'))]; say=lambda *a:print(*a,flush=True)
def share(s,y,x,h=128):
    """how much of the square h px at (y, x) of surface s lies in set A"""
    return sum(max(0,min(y+h,i*1152+1024)-max(y,i*1152))*max(0,min(x+h,j*1152+1024)-max(x,j*1152)) for q,i,j in A if q==s)/h/h
z4,z5,z10=(np.load(f'{H}/big/CARD/{f}.npz') for f in ('IN4','IN5','IN10')); R={}; first=np.load(f'DISK/Prizes/LAYOUT/F_{SEGS[0]}.npz')['names'].tolist(); say('columns of the stored scan numbers that are plain greys:',[n for n in first if n.lower().startswith(('g','m'))][:24]); 
v10=z10['v']; v4=z4['v']; k10=np.flatnonzero(z10['kind']=='lotP4'); k4=np.flatnonzero(z4['kind']=='real'); kt=np.flatnonzero(z4['name']=='twin'); cm=lambda v:v.astype(np.float32).reshape(16,8,16,8,16).mean((2,4))          # 16 layers, 8 x 8 cells
g4=[int(l.split('bare places')[1].split()[0]) for l in open(f'{H}/logs/lists_e9.log') if 'bare places' in l]; of=np.repeat(np.arange(len(g4)),g4)
for si,s in enumerate(SEGS):
    f=np.load(f'DISK/Prizes/LAYOUT/F_{s}.npz'); nm=f['names'].tolist(); col=[nm.index(f'G{k}') for k in range(16)]; G=f['F'][...,col].astype(np.float32); hy,hx,_=G.shape; flat=G.reshape(-1,G.shape[-1]); ok=np.isfinite(flat).all(1)
    L=[('the test page, crops by lot',i,v10[i]) for i in k10 if z10['wind'][i]==si]+[('the test page, crops with ink',i,v4[i]) for i in k4 if z4['grp'][i]//1000==si]+[('bare places of the made strokes',i,v4[i]) for i in kt if of[z4['grp'][i]]==si]
    for t,i,v in L:
        off=8 if t.startswith('bare') else 0; v=np.pad(v[:,off:128-off,off:128-off],((0,0),(0,2*off),(0,2*off)))          # the made strokes' places lie half a cell off the grid of cells
        m=cm(v); whole=(v.min(0)>0).reshape(8,16,8,16).all((1,3)); w=np.argwhere(whole); best=None
        if not len(w): R.setdefault(t,[]).append((s,int(i),99.,-1,-1)); continue
        cy,cx=w[np.argmin(np.abs(w-3.5).sum(1))]; c=m[:,cy,cx]; d=np.where(ok,np.abs(flat-c).max(1),9e9)          # a cell without holes, as near the middle as there is one
        for p in np.argsort(d)[:60]:
            y,x=p//hx-cy,p%hx-cx
            if y<0 or x<0 or y+8>hy or x+8>hx: continue
            e=float(np.abs(G[y:y+8,x:x+8]-m.transpose(1,2,0))[whole].mean())
            if best is None or e<best[0]: best=(e,int(y)*16-off,int(x)*16-off)
        R.setdefault(t,[]).append((s,int(i),*(best or (99.,-1,-1))))
    say(s,{t:sum(r[0]==s for r in v) for t,v in R.items()},'found to half a grey:',sum(r[2]<.5 for v in R.values() for r in v if r[0]==s),'of',sum(r[0]==s for v in R.values() for r in v))
for t,v in R.items():
    lost=sum(r[2]>=.5 for r in v); v=[r for r in v if r[2]<.5]; q=[share(r[0],r[3],r[4]) for r in v]; say(f'{t}: {len(v)} crops found ({lost} not found); touching set A {sum(a>0 for a in q)}, wholly in it {sum(a>.999 for a in q)}, {np.mean(q):.3f} of their area; blocks of 1,024 px that touch it: {len({(r[0],r[3]//1024,r[4]//1024) for r,a in zip(v,q) if a>0})} of {len({(r[0],r[3]//1024,r[4]//1024) for r in v})}')
json.dump({t:[(*r,share(r[0],r[3],r[4])) for r in v] for t,v in R.items()},open(f'{H}/out/LIST_5d7.json','w'))
JU=np.load(f'{H}/big/P4S/JUDGE.npz'); tot=ins=0
for s in SEGS:
    M=JU[s]; I=np.zeros(M.shape,bool)
    for q,i,j in A:
        if q==s: I[i*72:i*72+64,j*72:j*72+64]=1
    tot+=M.sum(); ins+=(M&I).sum()
say(f'cells that could be judged on Paris 4 (JUDGE.npz): {int(tot)}, in set A {int(ins)} = {ins/tot:.3f}')
