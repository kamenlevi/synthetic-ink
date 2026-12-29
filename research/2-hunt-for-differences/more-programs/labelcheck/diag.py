"""lab labelcheck POST-HOC diagnostic (after LABELCHECK.json 0abb7c2f and the word; no word change, disclosed):
 (a) section 4's EDGE at (0,0) with non-finite letters dropped (analyze.py passed nan rows to tratio.est, so whole places went nan);
 (b) labels only (no CT): does the label component(s) under K reach beyond K (same-id neighbours, which are neither masked nor counted as 'other ink')?"""
import os, sys, json
for v_ in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v_]='4'
sys.path[:0]=['LABS/basics','LABS/tratio']
import basics as BS, numpy as np, cv2, tratio as TR
J=json.load(open('out/LABELCHECK.json')); R=J['real']; S6=[tuple(x) for x in J['S6']]; j=S6.index((0,0)); pl=np.array([o['place'] for o in R])
E=np.array([o['edge6'][j] for o in R],float); rg=np.array([o['ring6'][j] for o in R],float)
ok=np.isfinite(rg); ring=TR.est(rg[ok][None],pl[ok]); print(f'(a) ring dose (0,0): {ring[0]:+.4f} [{ring[1]:+.4f}, {ring[2]:+.4f}] n {ok.sum()}')
vals=[]
for b,nm in enumerate(BS.BN):
    v=E[:,b]-ring[0]; f=np.isfinite(v); e=TR.est(v[f][None],pl[f]); vals.append(e); print(f'    {nm:8s} n {f.sum():3d}  {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]  / deep {e[0]/vals[0][0]:.3f}')
import tr2 as T2
z,K=T2.load_letters('i',T2.LET_MD5['i']); Z=np.load(f'{T2.OUT}/TR2_i.npz',allow_pickle=True); sel=np.isfinite(Z['l4']); P=T2.cg5.Pack(T2.E.PACK,0,'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())])
out=[]; i=0
for w in sorted(set(z['w'][sel].tolist())):
    lab=np.asarray(P.lab[w]); H,Wd=lab.shape
    for q in np.flatnonzero(sel&(z['w']==w)):
        k=K[q]; own=tuple(int(v) for v in z['own'][q]); M=32; y0,x0=max(0,own[0]-M),max(0,own[1]-M); y1,x1=min(H,own[0]+k.shape[0]+M),min(Wd,own[1]+k.shape[1]+M)
        Kw=np.zeros((y1-y0,x1-x0),bool); Kw[own[0]-y0:own[0]-y0+k.shape[0],own[1]-x0:own[1]-x0+k.shape[1]]=k; lw=lab[y0:y1,x0:x1]
        ids=np.setdiff1d(np.unique(lw[Kw]),[0]); same=np.isin(lw,ids)&~cv2.dilate(Kw.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        d=cv2.distanceTransform((~Kw).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE); dsame=float(d[same].min()) if same.any() else np.inf
        out.append(dict(nids=len(ids),same_px=int(same.sum()),same_K=float(same.sum()/k.sum()),dsame=dsame,iso=R[i]['iso'])); i+=1
nid=np.array([o['nids'] for o in out]); sp=np.array([o['same_px'] for o in out]); ds=np.array([o['dsame'] for o in out]); iso=np.array([o['iso'] for o in out])
print(f'(b) {len(out)} letters: ids under K: 1 in {np.mean(nid==1):.3f}, >1 in {np.mean(nid>1):.3f}; same-id px beyond K+2 px within the K+32 box: any in {np.mean(sp>0):.3f} (isolated {np.mean(sp[iso]>0):.3f}); within 24 px of K: {np.mean(ds<=24):.3f} (isolated {np.mean(ds[iso]<=24):.3f}); median same px / |K| where any {np.median([o["same_K"] for o in out if o["same_px"]>0]) if (sp>0).any() else 0:.3f}')
print(f'    isolated AND no same-id px within 24 px: {int((iso&(ds>24)).sum())} letters')
