"""gaps1b.py: gaps1.py found NO pair of facing ends (0 in 539 windows; the outlines are blobs and their breaks are marked 'unknown'). GEOMETRY ALONE again, no scan read, four looser definitions counted side by side with their chance rate (all outlines but the end's own slid by lot, ten times). A gap here = from a true end, along its direction (or turned by up to T degrees), .15 to .60 mm without drawn ink in a band .7 of a width wide, then another drawn piece that fills at least half of the band and goes on for .20 mm or more; 35 degrees or more off the line of writing.
A: T 0; B: T 12; C: T 25; D: T 25 and the other piece must lie in line by itself (its own long axis within 30 degrees of the gap, twice as long as wide)."""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,gaps1 as G,rd; from scipy import ndimage as ndi
H,A,mm=G.H,G.A,G.mm; t0=time.time(); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; r=np.random.default_rng(36); TT=np.arange(0,mm(.85),2.); SS=np.linspace(-.35,.35,9)
def hit(ink,tip,d,w,sh=(0,0)):
    """-> length of the gap in px, or None"""
    P=tip+TT[:,None,None]*d+(SS*w)[None,:,None]*np.array([-d[1],d[0]]); P=P-np.array(sh); y,x=np.rint(P[...,0]).astype(int),np.rint(P[...,1]).astype(int); ok=(y>=0)&(y<1024)&(x>=0)&(x<1024)
    if not ok.all(): return None
    f=ink[y,x].mean(1); k=np.flatnonzero(f>=.5)
    if not len(k): return None
    k=k[0]; g=TT[k]
    return g if mm(.15)<=g<=mm(.60) and f[:max(k-1,1)].mean()<=.03 and k+int(mm(.20)/2)<len(f) and f[k:k+int(mm(.20)/2)].mean()>=.6 else None
rot=lambda d,a:np.array([d[0]*np.cos(a)-d[1]*np.sin(a),d[0]*np.sin(a)+d[1]*np.cos(a)])
def best(ink,e,T,sh=(0,0)):
    o=[]
    for a in ([0] if T==0 else [0,-T/2,T/2,-T,T]):
        d=rot(np.array(e['dir']),np.radians(a))
        if G.off_line(d): g=hit(ink,np.array(e['tip']),d,e['w'],sh); o+=[(g,a,d)] if g is not None else []
    return min(o,key=lambda x:(abs(x[1]),x[0])) if o else None
N={k:0 for k in 'ABCD'}; L={k:0. for k in 'ABCD'}; ne=0; unk=[]; seen={k:set() for k in 'ABCD'}
for n,(k,i) in enumerate([('y',i) for i in range(len(O))]+[('u',i) for i in range(len(U)) if U[i][0] not in shut]):
    lab=np.asarray(rd.win(f'{A}/y139{O[i][5]}/b0.npy',O[i][6]) if k=='y' else rd.win(f'{A}/new139up/b0.npy',U[i][0])); ink=lab==1
    if ink.sum()<400: continue
    E,_,l=G.ends(ink); ne+=len(E); big=np.repeat(np.repeat(l,2,0),2,1); ax={}
    for c in np.unique(l)[1:]:
        y,x=np.nonzero(l==c); C=np.cov(np.stack([y,x])); v,w=np.linalg.eigh(C); ax[c]=(np.sqrt(v[1]/max(v[0],1e-6)),w[:,1])
    for e in E:
        oth=ink&(big!=e['comp'])
        for q,T in (('A',0),('B',12),('C',25)):
            h=best(oth,e,T)
            if h:
                p=np.array(e['tip'])+h[2]*(h[0]+8); c=l[min(int(p[0]/2),511),min(int(p[1]/2),511)]; key=(n,min(e['comp'],c),max(e['comp'],c))
                if key not in seen[q]: seen[q].add(key); N[q]+=1; unk+= [float((lab[tuple(np.rint(np.array(e['tip'])+np.arange(4,h[0]-4,2)[:,None]*h[2]).astype(int).T)]==255).mean())] if q=='C' and h[0]>12 else []
                if q=='C' and c in ax and ax[c][0]>=2 and abs(ax[c][1]@h[2])>=np.cos(np.radians(30)) and key not in seen['D']: seen['D'].add(key); N['D']+=1
            for _ in range(10):
                s=r.uniform(mm(2),mm(4),2)*r.choice([-1,1],2); hh=best(oth,e,T,tuple(s)); L[q]+=.1*(hh is not None)
                if q=='C' and hh: p=np.array(e['tip'])+hh[2]*(hh[0]+8)-s; c=l[int(np.clip(p[0]/2,0,511)),int(np.clip(p[1]/2,0,511))]; L['D']+=.1*(c in ax and ax[c][0]>=2 and abs(ax[c][1]@hh[2])>=np.cos(np.radians(30)))
    if n%100==0: print(n,N,f'{time.time()-t0:.0f}s',flush=True)
print(f'{ne} ends;', '; '.join(f'{q}: {N[q]} gaps, by chance {L[q]:.0f} = {L[q]/max(N[q],1):.2f} of them' for q in 'ABCD')); print('share of the gap marked unknown (C), median',np.median(unk).round(2) if unk else None,f'{time.time()-t0:.0f}s DONE')
