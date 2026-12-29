"""score211.py TAG .. : the winner's net on 0211: how often an ink px gets a higher answer than a px of the same untouched place; ranges by pieces drawn again. (This net helped to mark the 56 pieces: at home they score too well.)"""
import sys,glob,os,time,numpy as np,cv2; from scipy.stats import rankdata; B='DISK/Prizes/SAMEINK/B211/'; O='LABS/sameink/run/'; KS=('real','ours','twin','none')
def auc(a,b): q=rankdata(np.r_[a,b]); return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
core=lambda m:cv2.erode(m[16:112,16:112].astype(np.uint8),np.ones((5,5),np.uint8))>0
for t in sys.argv[1:]:
    f=f'{O}b211-{t}'; t0=time.time()
    while not (os.path.exists(f+'_out.npy') and os.path.getmtime(f+'_out.npy')>os.path.getmtime(f+'_win.npy')) and time.time()-t0<100: time.sleep(1)
    Z=[np.load(q) for q in sorted(glob.glob(f'{B}{t}_[0-9].npz'))]; m=np.concatenate([z['mask'] for z in Z]); m0=np.concatenate([z['mask0'] for z in Z]); pc=np.concatenate([z['piece'] for z in Z]); pl=np.concatenate([z['place'] for z in Z]); n=len(m); y=np.load(f+'_out.npy').reshape(4,n,96,96); c=[core(a) for a in m]; c0=[core(a) for a in m0]; P={k:[y[j][i][(c0 if k=='real' else c)[i]][::4] for i in range(n)] for j,k in enumerate(KS)}; cat=lambda k,i:np.concatenate([P[k][j] for j in i]); al=np.arange(n)
    s={k:auc(cat(k,al),cat('none',al)) for k in KS[:3]}; u=np.unique(pc); by={q:al[pc==q] for q in u}; r=np.random.default_rng(0); d=[]
    for _ in range(200): i=np.concatenate([by[q] for q in r.choice(u,len(u))]); b=cat('none',i)[::3]; d.append([auc(cat(k,i)[::3],b) for k in KS[:3]])
    d=np.array(d); e=d[:,1]-d[:,0]; mean={k:np.array([a.mean() if len(a) else np.nan for a in P[k]]) for k in KS}
    print(f'{t}: {n} strokes, {len(u)} pieces | score',{k:round(float(v),3) for k,v in s.items()},f'ours less real {s["ours"]-s["real"]:+.3f} [{np.percentile(e,2.5):+.3f}, {np.percentile(e,97.5):+.3f}]','| seen (mean answer above .5)',{k:int((v>.5).sum()) for k,v in mean.items()},'| middle answer',{k:round(float(np.nanmedian(v)),2) for k,v in mean.items()})
