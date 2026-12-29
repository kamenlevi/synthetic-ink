"""p4_resp.py: SCAN ONLY. Is the response I assume for Paris 4 the right one? Beside a FREE edge of papyrus (dip outside deep, next sheet far) the scan's sharpening must dip below open air. Measured mean profile across such edges (column by column from the half-way face) against the same measure on a model: papyrus and air as two greys, the sheets as this very scan shows them (over the threshold), sent through (a) the response I assume, (b) a plain blur, (c) 0139's coarse response. The same on 0139, whose response is tested."""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats,face2 as F2,ink,rd,pub; import feat4 as F4; from scipy import ndimage as ndi,signal as sg
H=pub.H; g=np.zeros((15,15,15),np.float32); g[7,7,7]=1; U=np.arange(-3,6.1,.5)
def prof(V,thr,sel=None):
    f,dp=F2.half(V,thr,blur=(.4,.6,.6)); L=len(V); y,x=np.indices(f.shape); at=lambda z:(lambda z,i:V[i,y,x]*(1-z+i)+V[i+1,y,x]*(z-i))(*(lambda z:(z,z.astype(int)))(np.clip(z,0,L-1.001))); ok=np.isfinite(f); g0=np.where(ok,f,0); far=np.maximum.reduce([np.where(g0+u<=L-1,at(g0+u),999) for u in (2.,3.,4.,5.)]); s=(ok&(far<thr-12)&(g0<L-6)&(V.min(0)>0)) if sel is None else sel&ok; return np.array([at(g0+u)[s].mean() for u in U]),s
def model(V,thr,air,pap,K): B=np.where(ndi.gaussian_filter(V.astype(np.float32),.5)>thr,pap,air).astype(np.float32); B=np.pad(B,((7,7),(0,0),(0,0)),mode='edge'); return sg.fftconvolve(B,K,mode='same')[7:-7]
def run(nm,Vs,thr,air,pap,own):
    R={};n=0
    for V in Vs:
        V=V[:,100:612,100:612].astype(np.float32); p,s=prof(V,thr); n+=int(s.sum()); R.setdefault('MEASURED',[]).append(p)
        for k,K in (('response assumed',ink.kern(own,7)),('plain blur .6 px',(lambda b:b/b.sum())(ndi.gaussian_filter(g,.6))),('0139 coarse response',ink.kern('physics',7))): W=model(V,thr,air,pap,K); q,_=prof(W,thr,None); R.setdefault(k,[]).append(q)
    print(f'\n{nm}: {n} free columns; px outside the face','  '.join(f'{u:+.1f}' for u in U))
    for k,v in R.items(): m=np.nanmean(v,0); print(f'  {k:22s}',' '.join(f'{x:5.0f}' for x in m),f' lowest {m[8:].min()-air:+.1f} against open air')
blocks=[(str(z['seg']),z['yx']) for z in (np.load(f'{H}/big/D2/R7_P4_{j}.npz') for j in (3,20,45))]; run('Paris 4',[F4.block(F4.Cache(s,130),int(y),int(x))[:,32:-32,32:-32] for s,(y,x) in blocks],70.,42.,105.,'p4')
W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); run('PHerc 0139',[rd.win(f'DISK/Prizes/atra9/y139{W[i][5]}/v.npy',W[i][6]) for i in (5,80,200)],78.,43.,121.,'physics')
