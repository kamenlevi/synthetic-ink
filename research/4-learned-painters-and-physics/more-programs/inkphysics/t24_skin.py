"""The skin's own pattern in true strength (fine scan, its own filter taken out), as film mass in grey x px of the coarse scan, by wave band; and how much of it the coarse scan shows (regression of the fine skin on the coarse one, bare papyrus only)."""
import sys,glob,os,json; sys.path.insert(0,'code'); import numpy as np,ink,mach as M,patch as P,kernel as KE; from scipy import ndimage as ndi
CA='TMP'; S=[l for f in ('out/FIRST12.json','out/MORE16.json') for l in json.load(open(f)) if os.path.exists(f'{CA}/{os.path.basename(M.pf(l))}')]
BD=((2.1,4.3),(4.3,8.5),(8.5,17.),(17.,34.)); T=1.0          # waves in coarse px; skin 1 px thick
fz=np.linspace(-.5,.5,1001)
def resp2(f_c):      # mean over 3..10 um below the face of the 2.4 um scan's picture of a layer 1 coarse px thick centred 8 um deep, per unit grey of matter in it
    f=f_c*2.399/9.362; R=np.sqrt(f*f+fz*fz); K=KE.unsharp(R)*KE.phase(R,2.399e-6,78.,.2197,1000.,KE.DB78)*np.exp(-2*np.pi**2*1.15**2*R*R); a=T*9.362/2.399; L=np.sinc(fz*a)*a; d=np.arange(3,10.1,2.4); return float(np.mean([(K*L*np.cos(2*np.pi*fz*(x-8)/2.399)).sum()*(fz[1]-fz[0]) for x in d]))
g=[resp2(1/np.sqrt(a*b)) for a,b in BD]; print('picture of the skin in the 2.4 um scan per unit of matter, by band',np.round(g,2)); V_=[];C_=[];X_=[];N_=[]; p=dict(ink.STD,depth=-.85)
for l in S:
    z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); d=np.load(M.pf(l)); V=z['V'].astype(np.float32)/2; ok0=np.isfinite(z['bot'])&(z['bot']<V.shape[0]-10)&(z['bot']-z['top']>8); b=np.where(ok0,z['bot'],0); y,x=np.indices(ok0.shape); s=np.zeros(ok0.shape,np.float32)
    for q in (3,5.4,7.8,10.2): zz=np.clip(b-q/2.399,0,len(V)-2); fl=zz.astype(int); s+=(V[fl,y,x]*(1-zz+fl)+V[fl+1,y,x]*(zz-fl))/4
    # to the coarse px grid (average over a coarse px)
    st=2.; at=d['at']; sh=z['sh']; w=lambda A,sg:ndi.gaussian_filter(np.where(ok0,A,0),sg)/(ndi.gaussian_filter(ok0*1.,sg)+1e-3); cw=ndi.gaussian_filter(ok0*1.,.8); A=w(s,.8); yy=(P.c2f(np.arange(at[0],at[0]+176)+sh[1],'F2')-d['F2at'][0]+.5)/st-.5; xx=(P.c2f(np.arange(at[1],at[1]+176)+sh[2],'F2')-d['F2at'][1]+.5)/st-.5; Y,X=np.meshgrid(yy,xx,indexing='ij'); F=ndi.map_coordinates(A,[Y,X],order=1); W=ndi.map_coordinates(cw,[Y,X],order=1)>.7
    Vc=d['C'][6:23]; f=ink.face(Vc); H,ok=ink.skinmap(Vc,f,p); ok&=W; lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; m=ok&(lab==0); m[:12]=m[-12:]=0; m[:,:12]=m[:,-12:]=0; hp=lambda A,s1,s2:(lambda u:u(s1)-u(s2))(lambda sg:ndi.gaussian_filter(np.where(ok,A,0),sg)/(ndi.gaussian_filter(ok*1.,sg)+1e-3) if sg>0 else np.where(ok,A,0))
    # bands by difference of Gaussians whose half-power waves are the band's ends
    r=[]
    for a,bb in BD: s1,s2=a*.187 if a>2.2 else 0.,bb*.187; u,v=hp(F,s1,s2)[m],hp(H,s1,s2)[m]; r.append(((u*u).mean(),(v*v).mean(),(u*v).mean()))
    if m.sum()>1500: V_.append(r); N_.append(m.sum())
r=np.average(np.array(V_),axis=0,weights=N_); print(len(V_),'patches, bare px',sum(N_)); print('waves (coarse px)          ',[f'{a}-{b}' for a,b in BD]); print('fine skin pattern, grey rms ',np.sqrt(r[:,0]).round(2)); tr=np.sqrt(r[:,0])/np.array(g); print('  taken back: matter, rms   ',tr.round(2)); print('coarse scan own skin map rms',np.sqrt(r[:,1]).round(2)); print('likeness of the two         ',(r[:,2]/np.sqrt(r[:,0]*r[:,1])).round(3)); print('slope fine matter on coarse ',(r[:,2]/r[:,1]/np.array(g)).round(3)); np.savez('out/SKIN.npz',band=np.array(BD),rms=tr,slope=r[:,2]/r[:,1]/np.array(g),r=(r[:,2]/np.sqrt(r[:,0]*r[:,1])),g=np.array(g))
