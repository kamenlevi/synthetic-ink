"""lab ink139 curve0500.py: geometry only. Which way do the sheets of 0500P2 bend against the direction their layers run? Layers run along n = rows x columns in 0139, 0814 and 0500P2 (lab reader0211, DIRECTION_0500P2.md and DIRECTION_PUBLIC.md, from the scan).
bend = change of n along the sheet per px, over +-L px, along the more curved of 24 directions, averaged over the piece with its sign: below 0 = n points to the hollow side (as in a roll seen from outside: layers run inward), above 0 = to the outer side. Share = nodes with that sign. Radius = 1/bend.
Axis: point nearest to all normals, for a group of pieces, fitted without drift; share of nodes with n towards it."""
import sys; PART=sys.argv[1]; sys.argv=['x']; src=open('LABS/ink139/code/allpieces.py').read().rsplit('\nmain()',1)[0]; exec(src); import cv2
T=[s for s in S if s['sample']=='PHerc0500P2']+[s for s in S if s['seg'] in ('PLACE','PLACE','PLACE','PLACE','PLACE','PLACE')]; T=[s for s in T if (PART=='yard')==(s['sample']!='PHerc0500P2') and (PART!='wrap' or 'wrap' in s['long']) and (PART!='big' or 'wrap' not in s['long'])]; R={}; G={}
def bend(M,L):
    ok=(M>0).all(-1); st=max(1,L//20); m=M.copy(); m[~ok]=0; w=ok.astype(np.float32); s=max(1.,st/3); W=cv2.GaussianBlur(w,(0,0),s); m=cv2.GaussianBlur(m,(0,0),s)/np.maximum(W,1e-6)[...,None]; m[(W<.6)|~ok]=np.nan
    gy,gx=np.gradient(m,axis=0),np.gradient(m,axis=1); n=np.cross(gy,gx); n/=np.linalg.norm(n,axis=-1,keepdims=True); H,Wd=ok.shape; B=[]
    for a in np.arange(12)*np.pi/12:
        dy,dx=int(round(st*np.sin(a))),int(round(st*np.cos(a))); A=np.full((H,Wd),np.nan); y0,y1,x0,x1=abs(dy),H-abs(dy),abs(dx),Wd-abs(dx)
        if y1<=y0 or x1<=x0: B.append(A); continue
        f=lambda q,sg: q[y0+sg*dy:y1+sg*dy,x0+sg*dx:x1+sg*dx]; e=f(m,1)-f(m,-1); d=np.linalg.norm(e,axis=-1); A[y0:y1,x0:x1]=((f(n,1)-f(n,-1))*e).sum(-1)/d**2; B.append(A)
    B=np.stack(B); g=np.isfinite(B).all(0); 
    if g.sum()<20: return None
    B=B[:,g]; j=np.abs(B).argmax(0); b=B[j,np.arange(B.shape[1])]; return float(b.mean()),float((b<0).mean()),int(g.sum())
def axis(ks):
    x=np.concatenate([G[k][0] for k in ks]); n=np.concatenate([G[k][1] for k in ks]); u=n[:,:2]/np.linalg.norm(n[:,:2],axis=1,keepdims=True); p=np.c_[-u[:,1],u[:,0]]; b=(p*x[:,:2]).sum(1); w=np.ones(len(x))
    for _ in range(30): q=np.linalg.lstsq(p*w[:,None],b*w,rcond=None)[0]; r=p@q-b; w=1/np.sqrt(1+(r/(1.5*np.median(abs(r))+1e-6))**2)
    d=q-x[:,:2]; D=np.linalg.norm(d,axis=1); ang=np.degrees(np.arctan2(u[:,1],u[:,0])); c=(d*u).sum(1)/D; h=np.histogram(ang,12,(-180,180))[0]/len(ang); return q.round(0),round(float(np.median(abs(r)))),round(float(np.median(D))),round(float((c>0).mean()),2),int((h>.02).sum())*30
with TP(8) as ex:
    for s,e,M in ex.map(one,T):
        if e: print('NOT READ',s['seg'],e); continue
        x,_,_,n=geo(M); i=np.random.default_rng(0).permutation(len(x))[:600]; G[s['seg']]=(x[i],n[i]); L1=bend(M,200); L2=bend(M,400); f=lambda b: 'too small' if b is None else f"bend {1e4*b[0]:+5.1f} e-4/px, radius {abs(1/b[0]):5.0f} px, hollow side {100*b[1]:3.0f} % of {b[2]}"; ny=np.median(n,0).round(2).tolist(); R[s['seg']]=(L1,L2); print(s['sample'][5:],s['seg'],s['long'][15:45],'| +-200 px:',f(L1),'| +-400 px:',f(L2),'| median n',ny,flush=True)
Z=[s for s in T if s['sample']=='PHerc0500P2' and s['seg'] in G]; wr=[s['seg'] for s in Z if 'wrap' in s['long']]; bg=[s['seg'] for s in Z if 'wrap' not in s['long']]
for nm,k in [y for y in (('0139',[s['seg'] for s in T if s['sample']=='PHerc0139']),('0814',[s['seg'] for s in T if s['sample']=='PHerc0814']),("0500P2 pieces named 'wrap'",wr),('0500P2, the others',bg)) if y[1]]: print(nm,len(k),'pieces: axis, miss, distance, share of n towards it, degrees of the turn covered',axis(k))
json.dump(R,open(O+f'CURVE_0500_{PART}.json','w'))
