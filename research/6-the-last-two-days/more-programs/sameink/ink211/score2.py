"""score2.py PLACE TAG .. : as score211.py, but with ONE control for all rows: every untouched bare place of 0211's ground that any row has drawn (each place once), so that a row can't look better or worse by the luck of its own places. Ranges: pieces and control places drawn again."""
import sys,glob,os,time,numpy as np,cv2; from scipy.stats import rankdata; B='DISK/Prizes/SAMEINK/B211/'; O='LABS/sameink/run/b211-'
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
core=lambda m:cv2.erode(m[16:112,16:112].astype(np.uint8),np.ones((5,5),np.uint8))>0
C={}
for f in sorted(glob.glob(O+'*_out.npy')):
    t=os.path.basename(f)[5:-8]
    if not glob.glob(f'{B}{t}_[0-9].npz') or t.startswith(('food','syn','xt')) : continue          # syn, xt lie on PLACE_A's own ground: another numbering of places, so never in the common control
    Z=[np.load(q) for q in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; I=np.concatenate([z['info'] for z in Z]); y=np.load(f).reshape(4,len(I),96,96)[3]
    if 'none' not in Z[0].files: continue
    for k,i in enumerate(I[:,1]): C.setdefault(int(i),y[k][8:88:5,8:88:5].ravel())
C=np.stack(list(C.values())); print('control:',len(C),'untouched places, mean answer',round(float(C.mean()),3),'above .5:',round(float((C.mean(1)>.5).mean()),3))
for t in sys.argv[2:]:
    f=O+t; t0=time.time()
    while not (os.path.exists(f+'_out.npy') and os.path.getmtime(f+'_out.npy')>os.path.getmtime(f+'_win.npy')) and time.time()-t0<100: time.sleep(1)
    Z=[np.load(q) for q in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; m=np.concatenate([z['mask'] for z in Z]); m0=np.concatenate([z['mask0'] for z in Z]); pc=np.concatenate([z['piece'] for z in Z]); n=len(m); y=np.load(f+'_out.npy').reshape(4,n,96,96); P={k:[y[j][i][core((m0 if k=='real' else m)[i])][::5] for i in range(n)] for j,k in enumerate(('real','ours','twin'))}; s={k:auc(np.concatenate(v),C.ravel()[::3]) for k,v in P.items()}; u=np.unique(pc); by={q:np.flatnonzero(pc==q) for q in u}; r=np.random.default_rng(0); d=[]
    for _ in range(150): i=np.concatenate([by[q] for q in r.choice(u,len(u))]); c=C[r.integers(len(C),size=200)].ravel()[::4]; d.append([auc(np.concatenate([P[k][j] for j in i])[::3],c) for k in ('real','ours')])
    d=np.array(d); e=d[:,1]-d[:,0]; mean={k:np.array([a.mean() if len(a) else np.nan for a in v]) for k,v in P.items()}; print(f'{t}: {n} strokes, {len(u)} pieces |',{k:round(float(v),3) for k,v in s.items()},f'ours [{np.percentile(d[:,1],2.5):.3f}, {np.percentile(d[:,1],97.5):.3f}] less real {s["ours"]-s["real"]:+.3f} [{np.percentile(e,2.5):+.3f}, {np.percentile(e,97.5):+.3f}] | seen',{k:int((v>.5).sum()) for k,v in mean.items()})
