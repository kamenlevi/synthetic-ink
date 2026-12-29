"""closed2.py state I N | join N: closed139.py's points, with the test rules's own distances. A cell of 0139 is closed: nearer than 24 + 6 voxels to LIST_81a (teaching=True), or than 160 + 8 to the 24 squares by lot or T's eleven; a cell off the mesh takes the state of the nearest placed one, farther than 128 px it is closed.
KEPT DONORS: 0139: cells near those squares but off LIST_81a (they teach nowhere anyhow); 0841, 0009B: one window in ten by lot, with everything on the same papyrus shut to teaching.
-> TEACH.npz, KEPTDONOR.npz (pack: bool [windows, 64, 64]), places_PACK.npz"""
import sys,os,json,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import closed139 as C, near; from scipy import ndimage as ndi
PK=C.PK
def state(i,n):
    _,_,K=C.squares(); z=np.load(f'{H}/closed_{i}.npz'); P=z['P']; g=np.isfinite(P).all(-1); x=P[g].astype(float); S=np.full(g.shape,1,np.uint8); d=near.far(x,'0139',teaching=True,reach=40.)[0]; e=K.query(x,distance_upper_bound=180)[0]; v=np.zeros(len(x),np.uint8); v[e<168]=3; v[d<30]=2; S[g]=v
    for w in range(len(S)):
        if g[w].any() and not g[w].all(): q,ix=ndi.distance_transform_edt(~g[w],return_indices=True); u=S[w][tuple(ix)]; S[w]=np.where(g[w],S[w],np.where(q<=8,u,1))
    np.savez(f'{H}/state_{i}.npz',k=z['k'],S=S)
def join(n):
    N={p:C.names(p) for p in PK}; W={p:np.zeros((len(N[p]),64,64),np.uint8) for p in PK}; seen=0; c=C.c
    for i in range(n):
        z=np.load(f'{H}/state_{i}.npz')
        for (p,w),s in zip(z['k'],z['S']): W[PK[p]][w]=s; seen+=1
    assert seen==544; r=np.random.default_rng([128,9]); R={}
    look=json.load(open(f'{H}/BASE/LOOK_WINDOWS.json'))
    for p in PK[2:]: q=np.load(f'{C.L}/{p}_p.npz'); w=np.unique(q['mark_window'][q['place_mark']]); R[p]=sorted(r.choice(w,max(3,round(len(N[p])/10)),False).tolist())
    D={p:(W[p]==3) if p in PK[:2] else np.zeros(W[p].shape,bool) for p in PK}
    for p in PK[2:]:
        D[p][R[p]]=True
        for w,q in enumerate(N[p]):
            for s in PK[2:]:
                for v in R[s]:
                    e=N[s][v]
                    if e['seg']==q['seg'] and abs(e['y0']-q['y0'])<1056 and abs(e['x0']-q['x0'])<1056: a=((q['y0']+c>e['y0']-32)&(q['y0']+c<e['y0']+1056))[:,None]&((q['x0']+c>e['x0']-32)&(q['x0']+c<e['x0']+1056))[None]; W[p][w][a]=4
    T={p:W[p]==0 for p in PK}; assert all(not T[p][R[p]].any() for p in PK[2:]); np.savez_compressed(f'{H}/TEACH.npz',**T); np.savez_compressed(f'{H}/KEPTDONOR.npz',**D); json.dump(R,open(f'{H}/LIST_83c.json','w'))
    for p in PK:
        z=dict(np.load(f'{C.L}/{p}_p.npz')); I=np.pad((~T[p]).astype(np.int32).cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
        def free(w,q): y,x=q[:,0].astype(int),q[:,1].astype(int); a,b,e,g=y//16,(y+127)//16+1,x//16,(x+127)//16+1; return I[w,b,g]-I[w,a,g]-I[w,b,e]+I[w,a,e]==0
        k=free(z['mark_window'][z['place_mark']],z['place']); n0=[len(z['place']),len(z['beside']),len(z['bare'])]; m0=len(np.unique(z['place_mark'])); z['place_mark'],z['place']=z['place_mark'][k],z['place'][k]
        for t in ('beside','bare'): k=free(z[f'{t}_window'],z[t]); z[f'{t}_window'],z[t]=z[f'{t}_window'][k],z[t][k]
        for t in [q for q in ('even_ink','even_none') if f'{q}_window' in z]: z[f'{t}_window'],z[t]=z[f'{t}_window'][:0],z[t][:0]
        np.savez(f'{H}/places_{p}.npz',**z); w=W[p]; print(f'{p}: {len(N[p])} windows; cells: off the mesh {np.mean(w==1):.3f}, LIST_81a {np.mean(w==2):.3f}, squares by lot or T {np.mean(w==3):.3f}, kept donors\' papyrus {np.mean(w==4):.3f}, may teach {T[p].mean():.3f} | places {n0} -> {[len(z[t]) for t in ("place","beside","bare")]}, marks {m0} -> {len(np.unique(z["place_mark"]))}',flush=True)
if __name__=='__main__': join(int(sys.argv[2])) if sys.argv[1]=='join' else state(int(sys.argv[2]),int(sys.argv[3]))
