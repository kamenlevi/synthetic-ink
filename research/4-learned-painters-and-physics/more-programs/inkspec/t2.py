"""self-test of build.py's amounts: made-up texture with known links and a slant through the layers"""
from build import *; g=np.random.default_rng(1); r=[]
def tex(seed, sl):
    z=np.random.default_rng(seed).standard_normal((128,128,17)).astype(np.float32); z=cv2.GaussianBlur(z,(0,0),1.); o=[z[...,0]]
    for l in range(1,17): o.append(.8*np.roll(o[-1],sl,(0,1))+.6*z[...,l])
    return np.stack(o,-1)*np.linspace(5,60,17,dtype=np.float32)+100
X=tex(1,(0,1)); H=tex(2,(1,0)); use=np.zeros((128,128),bool); use[20:110,15:100]=1; k=use&BOX
def lk(Z):
    f=(Z-HB_(Z,8.))[20:110,15:100]; c=lambda a,b:(a*b).mean()/a.std()/b.std(); return [round(float(np.mean([c(f[...,l],np.roll(f[...,l+1],s,(0,1))) for l in range(16)])),2) for s in ((0,0),(0,-1),(0,1),(-1,0),(1,0))]
import time; t0=time.process_time(); print('links at shifts none, x-1, x+1, y-1, y+1'); print('X',lk(X)); print('H',lk(H)); Y=gsynth(X,use,k,g); A=amounts(X,use,H,k); print('gs',lk(Y)); print('am',lk(A))
print('seconds',round(time.process_time()-t0,1)); f=lambda Z:(Z-HB_(Z,2.))[k].std(0); print('strength am / X',(f(A)/f(X)).round(2)); print('am follows host', round(float(np.corrcoef((A-HB_(A,2.))[k].ravel(),(H-HB_(H,2.))[k].ravel())[0,1]),2))

x,y,h=map(np.array,(lk(X),lk(A),lk(H))); r1=f(A)/f(X); ok=[('am has X\'s links, not the host\'s',abs(y-x).max()<.08 and abs(y-h).max()>.2),('am has X\'s strength within 10 %',abs(r1-1).max()<.1),('gs has X\'s links',abs(np.array(lk(Y))-x).max()<.08),('am keeps the host\'s places',np.corrcoef((A-HB_(A,2.))[k].ravel(),(H-HB_(H,2.))[k].ravel())[0,1]>.5)]; [print('PASS' if b else 'FAIL',a) for a,b in ok]
