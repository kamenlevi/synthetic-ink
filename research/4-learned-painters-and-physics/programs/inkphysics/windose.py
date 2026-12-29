"""windose.py N: DOSE. The second generator's ink on a TRUE share of the judged bare px (.15, .30), in small (120 um) and large (360 um) spots, on the nine crops of winfine.py; the winner's net's log odds less the untouched papyrus -> big/WINFINE/dose_*.npz"""
import sys; exec(open('LABS/inkphysics/code/winfine.py').read().split("for j,l in enumerate(S_[:int(sys.argv[2])]):")[0].replace("sp=json.load(open(sys.argv[1]))","sp={}")); import reg as G
ARMS={'s15_120':(.15,120.),'s30_120':(.30,120.),'s15_360':(.15,360.),'s30_360':(.30,360.)}
for j,l in enumerate(S_[:int(sys.argv[1])]):
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); C=d['C'][6:23]; lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; L=lab[40:136,40:136]; b=np.load(f'{out}/bare_{j}.npz')['p']; co=ndi.binary_erosion(lab==0,iterations=4); core=co[40:136,40:136]; s=[f'real ink {b[L==1].mean():+.2f} bare {b[core].mean():+.2f}']; F=None
    for nm,(sh,sl) in ARMS.items():
        f=f'{out}/dose_{nm}_{j}.npz'
        if not os.path.exists(f):
            if F is None:
                F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w]; mask=np.kron(z['lab']==0,np.ones((2,2)))[:h,:w].astype(np.float32); RHO=FI.matter2(F)[0]; _,yy,xx=G.coords(d['at'],d['F2at'],'F2',z['sh'][:3],range(6,23)); iy=np.rint(np.interp(np.arange(h),yy,np.arange(176))).astype(int); ix=np.rint(np.interp(np.arange(w),xx,np.arange(176))).astype(int); box=np.zeros((176,176),bool); box[40:136,40:136]=core; cf=box[np.ix_(iy,ix)]&(mask>.5)
            g=ndi.gaussian_filter(np.random.default_rng(100+j).standard_normal(mask.shape).astype(np.float32),sl/FI.PX); q=np.quantile(g[cf],1-sh); m=mask/(1+np.exp(-(g-q)/(.12*g.std()))); D,_=FI.change(F,bot,m,dict(share=1.),7,RHO); dC=FI.to_coarse(D,d['at'],d['F2at'],z['sh'][:3]); np.savez(f,p=ask(np.where(C>0,np.clip(np.rint(C+dC),1,255),0)),share=float(m[cf].mean()))
        o=np.load(f); s.append(f'{nm} (share {float(o["share"]):.2f}) {o["p"][core].mean()-b[core].mean():+.2f}')
    print(j,l[0],' | '.join(s),f'{time.time()-t:.0f}s',flush=True)
