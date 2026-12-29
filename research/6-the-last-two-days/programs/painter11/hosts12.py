"""hosts12.py PART OF PER : bare papyrus for the painted lessons: real places of 160 x 160 px of PHerc 0139, none on one of the ten test windings (by segment name), only where the public label map was drawn, only cells open for teaching, no ink within 8 px of the place, 85 % sure bare, face found. PAINTER11/hosts_PART.npz"""
import sys,json; part,of,per=(int(q) for q in sys.argv[1:4]); sys.path[:0]=['LABS/sameink']; import same as S,numpy as np,cv2,time; K=S.K; A='DISK/Prizes/atra9'; C={'PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE','PLACE'}; T=np.load(S.B+'/TEACH.npz'); LS=np.load('LABS/real3b/LABELSCAN_0139.npz'); r=np.random.default_rng([31,part]); t0=time.time(); W=[(p,k) for p in ('y139a','y139b','y139c','y139d','new139up') for k,n in enumerate(json.load(open(f'{A}/{p}/names.json'))) if n['seg'] not in C and p in T.files and T[p][k].any()][part::of]; o={q:[] for q in ('V','f','ok','win')}; bx=lambda a,n:cv2.boxFilter(np.asarray(a,np.float64),-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT); V={p:np.load(f'{A}/{p}/v.npy',mmap_mode='r') for p in {w[0] for w in W}}; B={p:np.load(f'DISK/Prizes/OURREADER_W/labels/{p}_b.npy',mmap_mode='r') for p in V}
for p,w in W:
    c=T[p][w]>0
    if p in LS.files and LS[p].shape==T[p].shape: c&=LS[p][w]>0
    if c.sum()<100: continue
    b=np.asarray(B[p][w]); op=np.repeat(np.repeat(c,16,0),16,1); good=(bx(op,160)>=159.9**2)&(bx(b==1,176)==0)&(bx(b==0,160)>.85*160*160); at=np.argwhere(good[80:945:16,80:945:16])*16; n=0; took=[]
    for y,x in r.permutation(at)[:90] if len(at) else []:
        if any(abs(y-a)<96 and abs(x-q)<96 for a,q in took): continue
        X=np.asarray(V[p][w][:,y:y+160,x:x+160]); ok=X.min(0)>0
        if ok.mean()<.995: continue
        f,k=K.face(X); k&=ok
        if k[24:136,24:136].mean()<.7: continue
        o['V'].append(X); o['f'].append(K.smooth(f,k).astype(np.float32)); o['ok'].append(ok); o['win'].append(f'{p}|{w}|{y}|{x}'); took.append((y,x)); n+=1
        if n>=per: break
np.savez(f'DISK/Prizes/PAINTER11/hosts_{part}.npz',**{q:np.array(v) for q,v in o.items()}); print(part,len(o['win']),'bare places from',len({w.rsplit('|',2)[0] for w in o['win']}),'windows of',len(W),round(time.time()-t0),'s',flush=True)
