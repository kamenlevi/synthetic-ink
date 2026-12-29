"""winmeas.py SPEC.json N: the strong net on the film whose strength, spots and depth were measured in the fine scan (log-normal strength), on the nine crops of winfine.py; the lot is the first whose mean strength on the judged px lies within 10 % of the asked one -> big/WINFINE/meas_*.npz"""
import sys; exec(open('LABS/inkphysics/code/winfine.py').read().split("for j,l in enumerate(S_[:int(sys.argv[2])]):")[0]); import reg as G
def field(sh,p,seed,mask): rng=np.random.default_rng(seed); g=ndi.gaussian_filter(rng.standard_normal(sh).astype(np.float32),p['slen']/FI.PX); g=(g-g.mean())/g.std(); s=np.sqrt(np.log(1+p['vary']**2)); return ndi.gaussian_filter(mask.astype(np.float32),12/FI.PX)*np.clip(p['share']*np.exp(s*g-s*s/2),0,1)
for j,l in enumerate(S_[:int(sys.argv[2])]):
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); C=d['C'][6:23]; lab=np.asarray(P.label(l[5],l[6]))[int(l[3])-24:int(l[3])+152,int(l[4])-24:int(l[4])+152]; L=lab[40:136,40:136]; b=np.load(f'{out}/bare_{j}.npz')['p']; core=ndi.binary_erosion(lab==0,iterations=4)[40:136,40:136]; s=[f'real ink {b[L==1].mean()-b[core].mean():+.2f}']; F=None
    for nm,par in sp.items():
        f=f'{out}/meas_{nm}_{j}.npz'; q=dict(par); of=q.pop('otherface',0)
        if not os.path.exists(f):
            if F is None:
                F=d['F2']; h,w=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w]; mask=np.kron(z['lab']==0,np.ones((2,2)))[:h,:w].astype(np.float32); RHO=FI.matter2(F)[0]; _,yy,xx=G.coords(d['at'],d['F2at'],'F2',z['sh'][:3],range(6,23)); iy=np.rint(np.interp(np.arange(h),yy,np.arange(176))).astype(int); ix=np.rint(np.interp(np.arange(w),xx,np.arange(176))).astype(int); box=np.zeros((176,176),bool); box[40:136,40:136]=core; cf=box[np.ix_(iy,ix)]&(mask>.5)
            if q.get('vary'):
                for sd in range(200):
                    a=field(mask.shape,q,sd,mask)[cf].mean()
                    if abs(a/q['share']-1)<.1: break
            else: sd,a=7,q.get('share',1.)
            if of: tp=F.shape[0]-1-np.kron(z['top'],np.ones((2,2)))[:h,:w]; D,_=FI.change(F[::-1],tp,mask,q,sd,RHO[::-1]); D=D[::-1].copy()
            else: D,_=FI.change(F,bot,mask,q,sd,RHO)
            dC=FI.to_coarse(D,d['at'],d['F2at'],z['sh'][:3]); np.savez(f,p=ask(np.where(C>0,np.clip(np.rint(C+dC),1,255),0)),share=a,d=dC[:,40:136,40:136][:,core].mean(1))
        o=np.load(f); s.append(f'{nm} ({float(o["share"]):.2f}) {o["p"][core].mean()-b[core].mean():+.2f}')
    print(j,l[0],' | '.join(s),f'{time.time()-t:.0f}s',flush=True)
