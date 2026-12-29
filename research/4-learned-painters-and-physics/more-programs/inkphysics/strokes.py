"""strokes.py: outlines of pen strokes made up by rule (no real letter is read): bent bars, bows and rings, 28 to 60 px wide, 60 to 260 px long, as a pen of .25 to .55 mm would draw at 9.36 um."""
import numpy as np,cv2
def one(rng,n=360):
    im=np.zeros((n,n),np.uint8); c=n/2; w=float(np.clip(rng.normal(44,8),28,60)); L=float(rng.uniform(60,260)); a=rng.choice([0,np.pi/2,np.pi/4,-np.pi/4])+rng.normal(0,.25); kind=rng.choice(['bar','bow','hook','ring'],p=[.45,.3,.15,.1]); t=np.linspace(-.5,.5,60)
    if kind=='bar': x,y=t*L,rng.normal(0,.06)*L*np.sin(np.pi*(t+.5))
    elif kind=='bow': r=L/rng.uniform(1.2,3.5); th=t*L/r; x,y=r*np.sin(th),r*(1-np.cos(th))
    elif kind=='hook': x=np.where(t<.15,t*L,.15*L+(t-.15)*L*.3); y=np.where(t<.15,0,(t-.15)*L*.9)
    else: r=rng.uniform(38,80); th=2*np.pi*(t+.5)*rng.uniform(.7,1.); x,y=r*np.cos(th),r*np.sin(th)*rng.uniform(.8,1.1)
    x,y=x-x.mean(),y-y.mean(); X,Y=x*np.cos(a)-y*np.sin(a)+c,x*np.sin(a)+y*np.cos(a)+c; wd=w*(1+.15*np.sin(2*np.pi*(t*rng.uniform(.5,1.5)+rng.random())))
    for i in range(59): cv2.line(im,(int(X[i]*8),int(Y[i]*8)),(int(X[i+1]*8),int(Y[i+1]*8)),1,max(1,int(round(wd[i]))),cv2.LINE_AA if False else 8,3)
    ys,xs=np.nonzero(im); return im[ys.min():ys.max()+1,xs.min():xs.max()+1]
def lay(free,rng,want,margin=12,tries=400):
    """free: bool px where ink may lie. Lays strokes until 'want' px are inked. -> outline bool"""
    ok=cv2.erode(free.astype(np.uint8),np.ones((2*margin+1,)*2,np.uint8)); out=np.zeros(free.shape,bool); near=np.zeros(free.shape,bool); n=0; S=ok.cumsum(0).cumsum(1).astype(np.int64)
    for _ in range(tries):
        if out.sum()>=want: break
        s=one(rng); h,w=s.shape
        if h>=free.shape[0]-2 or w>=free.shape[1]-2: continue
        y,x=int(rng.integers(0,free.shape[0]-h)),int(rng.integers(0,free.shape[1]-w)); m=s>0
        if ok[y:y+h,x:x+w][m].min()==0 or near[y:y+h,x:x+w][m].any(): continue
        out[y:y+h,x:x+w]|=m; near=cv2.dilate(out.astype(np.uint8),np.ones((41,41),np.uint8))>0; n+=1
    return out,n
