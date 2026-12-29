"""T2: made-up windows, made-up letters, KNOWN reader. The real px.smooth / px.rank_in / px.allow_of score 'letter minus its bare sites' exactly as score_ft.py does.
The reader's map = strength x (outline the reader believes in, softened) + blobby noise. The believed outline = the true label moved by d px, or drawn wider / tighter by w px. How much does the score move although the reader sees the SAME ink?"""
import os; [os.environ.__setitem__(v,'1') for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')]
import sys, numpy as np, cv2
sys.path.insert(0,'LABS/fasteval/code'); import probe as Q
R2=Q.imp('train3p4r2'); cg5,px,a2,run=R2.A.frozen(); cv2.setNumThreads(1); HW=px.HW
def letter(r,sw):
    if sw>=20:
        im=np.zeros((130,130),np.uint8); L=int(r.integers(25,70)); th=r.random()*np.pi; dx,dy=int(L/2*np.cos(th)),int(L/2*np.sin(th)); w=int(np.clip(r.normal(sw-1,6),12,40)); cv2.line(im,(65-dx,65-dy),(65+dx,65+dy),1,w); 
        if r.random()<.3: cv2.line(im,(65+dx,65+dy),(int(np.clip(65+dx-dy,10,120)),int(np.clip(65+dy+dx,10,120))),1,w)
        return im.astype(bool)
    im=np.zeros((80,80),np.uint8); k=int(r.integers(5)); a=lambda *p: cv2.polylines(im,[np.array(p,np.int32)],False,1,sw)
    if k==0: a((15,68),(40,12),(65,68)); a((25,48),(55,48))
    elif k==1: a((15,68),(15,12),(62,12))
    elif k==2: cv2.ellipse(im,(40,40),(25,27),0,0,360,1,sw)
    elif k==3: a((18,12),(18,68)); a((62,12),(62,68)); a((18,40),(62,40))
    else: a((12,12),(68,12)); a((40,12),(40,68))
    return im.astype(bool)
sd=lambda K: cv2.distanceTransform((~K).astype(np.uint8),2,5)-cv2.distanceTransform(K.astype(np.uint8),2,5)
def world(r,sw):
    lab=np.zeros((HW,HW),bool); L=[]
    for gy in range(5):
        for gx in range(6):
            if r.random()<.5: continue
            k=letter(r,sw); y,x=60+gy*190+int(r.integers(0,30)),40+gx*160+int(r.integers(0,20)); ys,xs=np.nonzero(k); k=k[ys.min():ys.max()+1,xs.min():xs.max()+1]; lab[y:y+k.shape[0],x:x+k.shape[1]]|=k; L.append((k,(y,x)))
    t=np.where(lab,200,0).astype(np.uint8); al=px.allow_of(t,np.ones((HW,HW),bool)); far=cv2.distanceTransform((~lab).astype(np.uint8),2,5); g=np.mgrid[-160:161:2,-160:161:2].reshape(2,-1).T; OFF=g[np.lexsort((g[:,1],g[:,0],(g**2).sum(1)))][1:]; O=[]
    for k,(y,x) in L:
        near=[]; own=np.zeros((HW,HW),bool); own[y:y+k.shape[0],x:x+k.shape[1]]=k; dk=cv2.distanceTransform((~own).astype(np.uint8),2,5)
        for dy,dx in OFF:
            a,b=y+dy,x+dx
            if a<0 or b<0 or a+k.shape[0]>HW or b+k.shape[1]>HW: continue
            s=(slice(a,a+k.shape[0]),slice(b,b+k.shape[1]))
            if far[s][k].min()<8 or dk[s][k].min()>64: continue
            if any(abs(a-p)<k.shape[0]+8 and abs(b-q)<k.shape[1]+8 for p,q in near): continue
            near.append((a,b))
            if len(near)==3: break
        if near: O.append((k,(y,x),near))
    return lab,al,O
def score(M,al,O):
    sm=px.smooth(M); sb=np.sort(sm[al]); rk=lambda k,p: float(px.rank_in(sb,sm[p[0]:p[0]+k.shape[0],p[1]:p[1]+k.shape[1]][k]).mean()); return [rk(k,o)-np.mean([rk(k,p) for p in n]) for k,o,n in O]
noise=lambda r,s: (lambda n: n/n.std())(cv2.GaussianBlur(r.standard_normal((HW,HW)).astype(np.float32),(0,0),s))
sig=lambda z: 1/(1+np.exp(-z)); J=[('true outline',0,0,0),('moved 1 px',1,0,0),('moved 2 px',2,0,0),('moved 2+2 px',2,2,0),('moved 4 px',4,0,0),('1 px wider',0,0,1),('2 px wider',0,0,2),('4 px wider',0,0,4),('1 px tighter',0,0,-1),('2 px tighter',0,0,-2),('4 px tighter',0,0,-4)]; BL=(1.5,3,6,10)
for sw in (22,):
    for amp in (.5,1.,2.):
        acc={j[0]:[] for j in J}
        for i in range(12):
            r=np.random.default_rng([3,sw,i]); lab,al,O=world(r,sw); d=sd(lab); n=.7*noise(r,6)+.7*noise(r,20)
            for bl in BL: acc.setdefault(f'map blurred {bl}',[]); acc[f'map blurred {bl}']+=score(cv2.GaussianBlur(sig(-1+amp*sig(-d/1.5)+n).astype(np.float32),(0,0),bl),al,O)
            for nm,dy,dx,w in J:
                b=sig(-(np.roll(d,(dy,dx),(0,1))-w)/1.5); acc[nm]+=score(sig(-1+amp*b+n).astype(np.float32),al,O)
        b=np.mean(acc['true outline']); print(f'stroke {sw} px, ink {amp}: score {b:.3f} over {len(acc["true outline"])} letters | '+'; '.join(f'{k} {np.mean(v)-b:+.4f} ({(np.mean(v)/b-1)*100:+.0f} %)' for k,v in acc.items() if k!='true outline'),flush=True)
