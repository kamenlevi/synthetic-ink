"""score11.py [BASE=a_base] TAG .. : the best model's answer to painted ink, all rows on the same strokes. seen = its answers on the stroke against untouched papyrus (.5 = not told apart), for the paint, for the same painter fed with bare papyrus, for real ink at home; SHARE = (paint less control) / (real less control). Strokes drawn again."""
import sys,glob,numpy as np,cv2; from scipy.stats import rankdata; B='DISK/Prizes/SAMEINK/B139T/'; O='LABS/sameink/run/b13T-'; T=sys.argv[1:]; base='a_base'
if T[0].startswith('BASE='): base=T.pop(0)[5:]
auc=lambda a,b:(lambda q:(q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b))(rankdata(np.r_[a,b])); core=lambda m:cv2.erode(m[16:112,16:112].astype(np.uint8),np.ones((5,5),np.uint8))>0
def load(t): Z=[np.load(f) for f in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; return tuple(np.concatenate([z[k] for z in Z]) for k in ('info','mask','mask0'))
I,m,m0=load(base); y=np.load(f'{O}{base}_out.npy').reshape(4,len(I),96,96); re={int(i[0]):y[0][k][core(m0[k])][::5] for k,i in enumerate(I)}; C={}
for k,i in enumerate(I): C.setdefault(int(i[1]),y[3][k][8:88:5,8:88:5].ravel())
C=np.stack(list(C.values())); G={base:({int(i[0]):y[1][k][core(m[k])][::5] for k,i in enumerate(I)},{int(i[0]):y[2][k][core(m[k])][::5] for k,i in enumerate(I)})}
for t in T:
    if t==base: continue
    i_,a,_=load(t); q=np.load(f'{O}{t}_out.npy'); q=q.reshape(4,len(i_),96,96)[1:3] if len(q)==4*len(i_) else q.reshape(2,len(i_),96,96); G[t]=tuple({int(i[0]):q[s][k][core(a[k])][::5] for k,i in enumerate(i_)} for s in (0,1))
r=np.random.default_rng(0); sc=lambda d,ks,c:auc(np.concatenate([d[k] for k in ks]),c); print('strokes',len(re),'untouched places',len(C))
for t,(p,w) in G.items():
    ks=sorted(set(p)&set(re)&set(G[base][0])); c=C.ravel()[::3]; v=[sc(d,ks,c) for d in (p,w,re,G[base][0])]; D=[]
    for _ in range(200): kk=[ks[a] for a in r.integers(len(ks),size=len(ks))]; cc=C[r.integers(len(C),size=len(C))].ravel()[::6]; D.append([sc(d,kk,cc) for d in (p,w,re,G[base][0])])
    D=np.array(D); f=lambda x:f'[{np.percentile(x,2.5):+.3f}, {np.percentile(x,97.5):+.3f}]'; sh=(D[:,0]-D[:,1])/(D[:,2]-D[:,1]); print(f'{t:10s} {len(ks):3d} strokes | paint {v[0]:.3f} control {v[1]:.3f} real {v[2]:.3f} | SHARE {100*(v[0]-v[1])/(v[2]-v[1]):.0f} % [{100*np.percentile(sh,2.5):.0f}, {100*np.percentile(sh,97.5):.0f}] | paint less control {v[0]-v[1]:+.3f} {f(D[:,0]-D[:,1])} | less {base} {v[0]-v[3]:+.3f} {f(D[:,0]-D[:,3])}',flush=True)
