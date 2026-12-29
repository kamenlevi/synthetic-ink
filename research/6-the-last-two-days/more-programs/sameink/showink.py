""""""
import sys,numpy as np,cv2
D='LABS/sameink/run/'; out,seed=sys.argv[1],int(sys.argv[2]); r=np.random.default_rng(seed)
R=np.load(D+'T_real_0.npz'); rx,ry=R['x'],R['y']
w=np.array([rx[:,l][ry==1].mean()-rx[:,l][ry==0].mean() for l in range(16)]); print('ink minus bare, layer by layer:',np.round(w,1)); w=w/np.abs(w).sum()
def tile(x,y):
    g=np.tensordot(w,x.astype(np.float32),1); g=cv2.GaussianBlur(g,(0,0),1.6); b=g[y==0]; return np.clip((g-b.mean())/b.std()*42+105,0,255).astype(np.uint8)
def con(x,y): g=np.tensordot(w,x.astype(np.float32),1); g=cv2.GaussianBlur(g,(0,0),1.6); b=g[y==0]; return (g[y==1].mean()-b.mean())/b.std()
F={k:np.load(D+f'T_{k}_0.npz') for k in ('built','film')}; Y={k:F[k]['y'] for k in F}
def twin(k,n):
    a=ry[n]==1; c=[j for j in range(max(0,6*n-3),min(len(Y[k]),6*n+2))]; s=[((Y[k][j]==1)&a).sum()/max(1,((Y[k][j]==1)|a).sum()) for j in c]; return c[int(np.argmax(s))],max(s)
pick=[]
for n in r.permutation(len(rx)):
    b,sb=twin('built',n); f,sf=twin('film',n)
    if sb>.6 and sf>.6 and .12<(ry[n]==1).mean()<.5: pick.append((n,b,f))
    if len(pick)==5: break
X={k:F[k]['x'] for k in F}
print('all of them, stroke against papyrus in units of the papyrus noise: real',round(float(np.mean([con(rx[n],ry[n]) for n in range(150)])),2),*[f"{k} {np.mean([con(X[k][j],Y[k][j]) for j in range(0,len(X[k]),6)]):.2f}" for k in X])
rows=[('Where the ink is',[np.where(ry[n]==1,235,45).astype(np.uint8) for n,b,f in pick]),('Real ink',[tile(rx[n],ry[n]) for n,b,f in pick]),('New ink: pieces of real ink, on other papyrus',[tile(X['built'][b],Y['built'][b]) for n,b,f in pick]),('Old ink: calculated',[tile(X['film'][f],Y['film'][f]) for n,b,f in pick])]
S,G,H=256,14,58; W=5*S+6*G; im=np.full((4*(S+H)+G,W),24,np.uint8)
for i,(t,T) in enumerate(rows):
    y=i*(S+H); cv2.putText(im,t,(G,y+41),cv2.FONT_HERSHEY_SIMPLEX,1.05,240,2,cv2.LINE_AA)
    for j,q in enumerate(T): im[y+H:y+H+S,G+j*(S+G):G+j*(S+G)+S]=cv2.resize(q,(S,S),interpolation=cv2.INTER_CUBIC)
cv2.imwrite(out,im); print('wrote',out,im.shape,[tuple(int(v) for v in p) for p in pick])
