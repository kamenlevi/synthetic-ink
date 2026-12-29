"""which.py READER : is our ink MARKED or CHOSEN? If the pieces that get into our strokes are simply those that look like ink most, then the mean of their own answers at home predicts the higher answer in our windows. Also: answers by depth inside the label (px from its edge), home and made; how often each piece is used."""
import os,sys,glob,re; os.environ.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'); import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,cv2; from scipy.stats import spearmanr; torch.set_num_threads(1); f4=np.float32; D='LABS/sameink/'; R=D+'run/'; B='DISK/Prizes/SAMEINK/B211/'; s=open(D+'ink211/reader211.py').read(); exec(s[s.index('class DC'):s.index('def vary')]); n=sys.argv[1]; M=[]
for k in (1,2,3): m=N(); m.load_state_dict(torch.load(f'{R}W211_{n}_{k}.pt',weights_only=True)); M.append(m.eval())
def ask(x):
    with torch.no_grad(): return np.mean([np.concatenate([m(prep(x[a:a+4])).numpy() for a in range(0,len(x),4)]) for m in M],0)
z=np.load(B+'D.npz'); who=np.flatnonzero(np.char.startswith(z['place'].astype(str),'PLACE_A')); h=np.load(R+'R211_own_PLACE_A.npz'); ph=ask(h['x']); home={int(j):float(p[y==1].mean()) for j,p,y in zip(who,ph,h['y']) if (y==1).sum()>50}; px={int(j):int((y==1).sum()) for j,y in zip(who,h['y'])}
Z=[np.load(f) for f in sorted(glob.glob(B+'syn_PLACE_A_7[123]_[0-9].npz'))]; src=np.concatenate([q['sources'] for q in Z]); use={j:0. for j in home}; main=[];don=[]
for t in src:
    a=t.split(' | '); j=int(a[0].split()[1]); b=[int(w.split('.')[0]) for w in a[2:] if re.fullmatch(r'\d+\.\d+',w)]; main.append(home.get(j,np.nan)); don+= [home[q] for q in b if q in home]
    for q in b:
        if q in use: use[q]+=1
al=np.array(list(home.values())); w=np.array([px[j] for j in home],float); u=np.array([use[j] for j in home]); print(n,'answer on ink at home, a crop: plain mean %.2f, by px %.2f | of the main pieces in our strokes %.2f | of the pieces added %.2f'%(al.mean(),(al*w).sum()/w.sum(),np.nanmean(main),np.mean(don)),'| added pieces used: never',int((u==0).sum()),'of',len(u),'crops; the ten most used carry',round(float(np.sort(u)[-10:].sum()/u.sum()),2),'| use goes with size',round(float(spearmanr(u,w)[0]),2),', with the answer at home',round(float(spearmanr(u,al)[0]),2))
sy=np.load(R+'R211_syn90_PLACE_A.npz'); ps=ask(sy['x']); o=[]
for nm,p,Y in (('home',ph,h['y']),('ours',ps,sy['y'])):
    di=np.stack([cv2.distanceTransform((y==1).astype(np.uint8),cv2.DIST_L2,5) for y in Y]); k=Y==1; o.append(nm+' '+' '.join(f'{a}-{b}px {p[k&(di>=a)&(di<b)].mean():+.2f} ({(k&(di>=a)&(di<b)).sum()/k.sum():.2f})' for a,b in ((1,3),(3,6),(6,10),(10,15),(15,60))))
print(' | '.join(o))
