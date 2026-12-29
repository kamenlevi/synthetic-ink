"""p4s_lesson.py TAG K N [NB]: PHerc PARIS 4 AS THE LIST_b31, the lesson. SCAN ONLY: no label file of Paris 4 is opened here. Made ink of the recipe fixed on the other three scrolls (out/SPEC_<TAG>.json) on blocks of 1024 px of the eight surfaces of layout/RESULT_P4.md (LAYOUT's shut band stays out with a wide margin), through that scan's own response (kernel 'p4': physics of its set-up). Grey: air 42, papyrus 105 (modes of the scan); threshold at the same share between them as on the other scrolls (.44): 70. -> big/D2/<TAG>_P4_<j>.npz: X untouched, Y inked (42 numbers), M, full, G (free.py's numbers), where"""
import sys,os,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,ink,strokes as ST,pub,face2 as F2; import feat4 as F4,io4; from scipy import ndimage as ndi
H=pub.H; THR=70.; shut=json.load(open('LABS/layout/LIST_5c5.json'))['shut']
def blocks(nb):
    """nb blocks a surface at the most, wholly covered, more than 1200 px from every shut window; the lot is drawn once"""
    L=[]; r=np.random.default_rng(404)
    for s in io4.SEGS:
        g=io4.grid(s); q=[(s,y,x) for y in range(g.shape[0]//8) for x in range(g.shape[1]//8) if g[y*8:y*8+8,x*8:x*8+8].mean()>.95 and not any(a==s and abs(b-y*1024)<1200 and abs(c-x*1024)<1200 for a,b,c in shut.values())]; L+=[q[i] for i in r.permutation(len(q))[:nb]]
    return L
if __name__=='__main__':
    import prep_NN as P7; P7.thr=THR; tag,k,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nb=int(sys.argv[4]) if len(sys.argv)>4 else 8; par,fc=json.load(open(f'{H}/out/SPEC_{tag}.json'))['stranger']; par={a:tuple(b) if isinstance(b,list) else b for a,b in par.items()}; L=blocks(nb); t=time.time(); c=lambda a:a.reshape(64,16,64,16).mean((1,3))
    if k==0: import collections; print('blocks a surface',dict(collections.Counter(s for s,_,_ in L)),flush=True)
    for j in range(k,len(L),n):
        s,y,x=L[j]; f=f'{H}/big/D2/{tag}_P4_{j}.npz'
        if os.path.exists(f): continue
        V=F4.block(F4.Cache(s,130),int(y),int(x))[:,32:-32,32:-32]; X,nn=FE.raw(V); m,_=ST.lay(V.min(0)>0,np.random.default_rng([6,j]),want=.08*1024*1024); fa=F2.half(V,THR)[0]; d,M,_=ink.change(V,m,dict(par,thr=THR,K='p4',air=42.),seed=j,f=(fa+fc.get('shift',0.)).astype(np.float32)); Y,_=FE.raw(np.where(V>0,np.clip(V+d,1,255),0).astype(np.float32)); C=c(np.abs(M)); full=c(m*1.); w=full>.9
        np.savez(f+'.tmp.npz',X=X.astype(np.float32),Y=Y.astype(np.float32),n=nn.astype(np.float32),M=(C/max(np.median(C[w]),1e-6) if w.any() else C).astype(np.float32),full=full.astype(np.float32),G=P7.free(V).astype(np.float32),seg=s,yx=(y,x)); os.replace(f+'.tmp.npz',f); print(j,s,y,x,f'{time.time()-t:.0f}s; change by layer inside the strokes',d[:,m].mean(1).round(1).tolist(),flush=True)
    print('DONE',k)
