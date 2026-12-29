"""real_beside_painted.py OUT.png OUT.json : the page's picture 'real ink beside painted ink'. Six real strokes by lot out of the 556 of PHerc 0139 the painter was measured on (open teaching ground), six painted ones by lot out of the usable windows of tag b (bare places of the same scroll; the six places the checker closed are out). Seed 20261229, the first six of each lot; nobody chose or changed one. Middle row: the six bare places untouched, so everybody sees that the grain is the papyrus's own (the painted places come from another segment than most real strokes). Same steps for all rows: laid flat on the written face, the mean of the three layers there, inner 128 px, greys by the window's own mean and spread. The corners mark the 48 px square with most ink."""
import sys,json,glob,csv; a_=sys.argv[1:]; sys.argv=['x']; import numpy as np,cv2; D='DISK/Prizes/PAINTER11/'; BK='DISK/Prizes/SAMEINK/BANK_CLEAN/'; PK='LABS/PUBLISH_DEC/ink-painter'; sys.path.insert(0,PK); from ink_painter import core as C; from ink_painter.face import FACE; f4=np.float32; q=np.s_[16:144,16:144]; N=6
pl=list(csv.DictReader(open(PK+'/ink_painter/kinds/places.csv'))); row=np.concatenate([np.load(f)['row'] for f in sorted(glob.glob(D+'stats_[0-9].npz'))]); assert len(row)==len(pl)==887
r=np.random.default_rng(20261229); real=[int(i) for i in r.permutation([i for i,p in enumerate(pl) if p['scroll']=='PHerc 0139'])[:N]]
Z=[np.load(f) for f in sorted(glob.glob(D+'hosts_[0-9].npz'))]; win=np.concatenate([z['win'] for z in Z]).astype(str); J=json.load(open('LABS/checks/work/ext2c/keep/P12_HOSTS_OUT.json')); assert win[J['order_in_hosts']].tolist()==J['places']; F=[np.load(f) for f in sorted(glob.glob(D+'food_b_[0-9].npz'))]; I=np.concatenate([f['info'] for f in F]); h=I[:,-1].astype(int); use=np.flatnonzero(~np.isin(h,J['order_in_hosts'])); assert len(use)==1311; pick=[int(i) for i in r.permutation(use)[:N]]
names=dict(real=[dict(stroke=i,**{k:pl[i][k] for k in ('segment','y','x')}) for i in real],painted=[dict(window=i,place=win[h[i]],strength=round(float(I[i,3]),2)) for i in pick]); json.dump(names,open(a_[1],'w'),indent=1); print(json.dumps(names))
V=np.load(BK+'V.npy',mmap_mode='r'); R=np.load(BK+'R.npy',mmap_mode='r'); fb=np.load(BK+'D.npz')['f']; X=np.concatenate([f['x'][np.array([i-o for i in pick if 0<=i-o<len(f['x'])],int)] for f,o in zip(F,np.cumsum([0]+[len(f['x']) for f in F[:-1]]))]); 
order=[i for o,n in zip(np.cumsum([0]+[len(f['x']) for f in F[:-1]]),[len(f['x']) for f in F]) for i in pick if 0<=i-o<n]; Y=np.concatenate([f['y'] for f in F]); FH=np.concatenate([z['f'][:,16:144,16:144] for z in Z])
def flat(x,f): f=np.where(f>1,f,np.median(f[f>1])).astype(f4); f=cv2.GaussianBlur(f,(0,0),4); x=np.concatenate([x,x[-1:]]) if len(x)==16 else x; return C.shift_layers(x.astype(f4),(FACE-f).astype(f4))[7:10].mean(0)
def spot(m): b=cv2.boxFilter(m.astype(f4),-1,(48,48),anchor=(0,0),borderType=cv2.BORDER_CONSTANT)[:81,:81]; return np.unravel_index(int(b.argmax()),b.shape),float(b.max())
top=[(flat(np.asarray(V[row[i]])[(slice(None),)+q],np.asarray(fb[row[i]])[q]),spot(np.asarray(R[row[i]])[q]==1)) for i in real]; low=[(flat(X[order.index(i)],FH[h[i]]),spot(Y[i]==1)) for i in pick]
HN=np.concatenate([z['win'] for z in Z]); cut=np.cumsum([0]+[len(z['win']) for z in Z]); VH={}; 
for z,o in zip(Z,cut[:-1]):
    w=[h[i]-o for i in pick if 0<=h[i]-o<len(z['win'])]; v=z['V'] if w else None
    for k in w: VH[k+o]=v[k][(slice(None),)+q].copy()
def same(i):          # px without a label carry 0 in the lesson windows: the picture shows the papyrus there
    x,b=X[order.index(i)],VH[h[i]][:16]; return np.where(x==0,b,x)
low=[(flat(same(i),FH[h[i]]),spot(Y[i]==1)) for i in pick]; mid=[(flat(VH[h[i]],FH[h[i]]),None) for i in pick]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.family':'sans-serif','font.size':12,'text.color':'#1f1f1e'}); fig,ax=plt.subplots(3,N,figsize=(13,7.0),facecolor='#ffffff',gridspec_kw=dict(hspace=.06,wspace=.04))
nd=[np.asarray(V[row[i]])[(slice(7,10),)+q].min(0)<=1 for i in real]          # no scan there
for a,L,c,t in ((ax[0],top,'#2a78d6','real ink'),(ax[1],mid,None,'bare papyrus'),(ax[2],low,'#eb6834','the same, painted')):
    for k,(b,(g,sp)) in enumerate(zip(a,L)):
        ok=~nd[k] if a is ax[0] else np.ones(g.shape,bool); m,d=g[ok].mean(),g[ok].std(); g=np.ma.array(g,mask=~ok); cm=plt.get_cmap('gray').copy(); cm.set_bad('#f1efe8'); b.imshow(g,cmap=cm,vmin=m-2.6*d,vmax=m+2.6*d,interpolation='nearest'); b.set_xticks([]); b.set_yticks([]); [s_.set_visible(False) for s_ in b.spines.values()]
        if c is None: continue
        (y,x),_=sp
        for cy,cx,dy,dx in ((y,x,1,1),(y,x+47,1,-1),(y+47,x,-1,1),(y+47,x+47,-1,-1)): b.plot([cx,cx+9*dx],[cy,cy],color=c,lw=2); b.plot([cx,cx],[cy,cy+9*dy],color=c,lw=2)
    a[0].set_ylabel(t,fontsize=13,weight='bold',color='#1f1f1e')
fig.savefig(a_[0],dpi=110,bbox_inches='tight',facecolor='#ffffff'); print('ink in the marked squares: real',[round(s,2) for _,(_,s) in top],'painted',[round(s,2) for _,(_,s) in low])
