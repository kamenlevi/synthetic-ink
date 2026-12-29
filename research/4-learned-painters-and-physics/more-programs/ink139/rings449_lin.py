"""lab ink139 rings449.py <part> <parts> | read : the test page. Brightness by distance from the moved label's ink."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from f449 import *
B=[(0,4),(4,8),(8,12),(12,20),(20,32)]
def main(part,parts):
    OPEN=[r['window'] for r in csv.DictReader(open(EX),delimiter='\t')]; z=np.load(f'{LB}/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True); z={q:z[q] for q in z.files}; sel=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); MV=json.load(open(f'{OUT}/MOVES_449.json')); W={w['win']:w for w in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; st=json.load(open(f'{PK}/STORES.json'))['stores']; C=[]; geo=[]
    for n in OPEN[part::parts]:
        s,i=st[n][0],st[n][1]; V=rows(f'{PK}/sv_{s}.npy')(i); t0=rows(f'{PK}/t_{s}.npy')(i); pap=np.unpackbits(rows(f'{PK}/pap_{s}.npy')(i),axis=-1).astype(bool)[:,:1024]
        for m in W[n]['mask']: pap[slice(None,128) if 'N' in m else slice(-128,None) if 'S' in m else slice(None),slice(None,128) if 'W' in m else slice(-128,None) if 'E' in m else slice(None)]=False
        my,mx=MV[n]['move']; WM=np.array([x[pap].mean() for x in V]); t=moved(t0,my,mx,100); ink=t>=128; unk=(t>=64)&~ink; good=pap&~unk&~(V==0).any(0); dink=cv2.distanceTransform((~ink).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        for q in np.flatnonzero(sel&(z['name'].astype(str)==n)):
            sh=z['kshape'][q]; k=np.unpackbits(np.asarray(z['K'][q],np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool); ys,xs=np.nonzero(k); oy,ox=map(int,z['own'][q]); hit=[]
            for a in (0,1): y,x=ys+oy+a*my,xs+ox+a*mx; v=(y<1024)&(x<1024); hit.append(ink[y[v],x[v]].mean() if v.any() else np.nan)
            geo.append((q,*hit)); D=z['D'][q]
            for b,(py,px) in enumerate(((oy-my,ox-mx),tuple(map(int,D)))):
                if b==1 and D[0]<0: continue
                y,x=ys+py,xs+px; v=(y>=0)&(x>=0)&(y<1024)&(x<1024)
                if v.sum()<max(.8*len(y),100): continue
                K=np.zeros((1024,1024),bool); K[y[v],x[v]]=True; y0,y1,x0,x1=max(0,y[v].min()-66),min(1024,y[v].max()+67),max(0,x[v].min()-66),min(1024,x[v].max()+67); w=(slice(y0,y1),slice(x0,x1)); d=cv2.distanceTransform((~K[w]).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE); g=good[w]; di=dink[w]; near=(abs(d-di)<.01) if b==0 else (di>=8)
                m=[K[w]&g&(True if b==0 else di>=8)]+[(d>lo)&(d<=hi)&g&near for lo,hi in B]; r=(d>=32)&(d<=64)&(di>=32)&g
                if r.sum()<200 or m[0].sum()<80: continue
                X=V[:,y0:y1,x0:x1]; f=lambda c: X[:,c].astype(np.float64).mean(1)/WM if c.sum()>=30 else np.full(17,np.nan); C.append((q,b,np.array([f(c) for c in m])-f(r)))
    np.savez(f'{OUT}/RINGSL_{part}.npz',q=np.array([c[0] for c in C]),b=np.array([c[1] for c in C]),R=np.array([c[2] for c in C]),geo=np.array(geo)); print('part',part,len(C),flush=True)
def read():
    import glob; Z=[np.load(f) for f in glob.glob(f'{OUT}/RINGSL_*.npz')]; q,b,R,geo=[np.concatenate([z[k] for z in Z]) for k in ('q','b','R','geo')]; T=np.load(f'{LB}/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True); place=T['place'].astype(str); used=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); U=sorted(set(place[used])); rng=np.random.default_rng(59); Cd=np.stack([np.bincount(rng.integers(0,len(U),len(U)),minlength=len(U)) for _ in range(4000)]); g=np.searchsorted(U,place[q])
    def pool(M,s):
        M=np.asarray(M,float); M=M[:,None] if M.ndim==1 else M; o=[]; dd=[]
        for j in range(M.shape[1]): ok=s&np.isfinite(M[:,j]); n=np.bincount(g[ok],minlength=len(U)).astype(float); P=np.bincount(g[ok],M[ok,j],len(U))/np.maximum(n,1); w=np.sqrt(n); o.append((w*P).sum()/w.sum()); dd.append((Cd@(w*P))/(Cd@w))
        return np.array(o),np.array(dd).T
    iv=lambda v,d: f'{v:+.3f} [{np.nanpercentile(d,2.5):+.3f}, {np.nanpercentile(d,97.5):+.3f}]'; nm=['inside']+[f'{a}-{c}' for a,c in B]; Y=R[:,:,8:13].mean(2); sv={}
    print('letters',int((b==0).sum()),'places',len(set(place[q][b==0])),'twins',int((b==1).sum())); pg=np.array([(np.nanmean(geo[:,j])) for j in (1,2)]); print('outline on true ink of any letter: LIE %.3f WRONG %.3f'%tuple(pg))
    for v_,t_ in ((0,'letter'),(1,'twin')):
        v,d=pool(Y,b==v_); print(t_,'layers 14-18:',' | '.join(f'{a} {iv(v[j],d[:,j])}' for j,a in enumerate(nm))); r=np.nanmean(Y[:,3:5],1); s=Y[:,0]-r; v1,d1=pool(s,b==v_); v0,d0=pool(np.where(np.isfinite(s),Y[:,0],np.nan),b==v_); print('   inside minus 8-20 px',iv(v1[0],d1[:,0]),'share of inside %.2f [%.2f, %.2f]'%(v1[0]/v0[0],*np.percentile(d1[:,0]/d0[:,0],(2.5,97.5))) if v_==0 else '')
    print('by layer 6..22, x1000')
    for v_,t_ in ((0,'letter'),(1,'twin')):
        for j,a in enumerate(nm): v,_=pool(R[:,j],b==v_); print(f'{t_:6s} {a:7s}',' '.join(f'{1000*x:+4.0f}' for x in v))
read() if sys.argv[1]=='read' else [main(p,13) for p in range(int(sys.argv[1]),int(sys.argv[2]))]
