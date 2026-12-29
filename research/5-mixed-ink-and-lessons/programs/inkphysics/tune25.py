"""tune25.py scan | show : THE INK'S HEIGHT, THICKNESS AND COVER BY A FINER RULER. No net. the test page held the plates to seven marks that pool the planes -1 to 2 px; depth24.py shows real ink plane by plane, and there the plates lie too deep. Here the same marks one plane at a time (strength, fibre lines lost, likeness of neighbouring planes; planes 9.4 um apart), on the 18 hosts of the test page (old hosts, one real stroke's outline each), for
 top    height of the film's upper side over the levelled face (um)      t  its thickness (um)      share  how much of the stroke it covers      w2  width of a second, finer net of cracks (cells of 60 um; 0: none)
 clear  what stands out over the film (loose and raised fibres) is gone: 0 none, 1 all
The change of matter is a sum of two parts sent through the scan apart: film (ink of density rho for papyrus) and clearing; so clear and rho cost nothing more. rho is set so that the skin (planes 0 and 1) is as much brighter than its surroundings as real ink's step across the border says (edge24.py). -> out/TUNE25.npz (every sum), show: the misfit against real ink, spreads = the real marks' own errors, never under the floor."""
import sys,json,os,time; os.chdir('LABS/inkphysics'); sys.path.insert(0,'code'); import numpy as np,form3 as F,forms10 as X,choose10 as C0,depth24 as D2,fineink as FI; from scipy import ndimage as ndi
H=F.H; say=F.say; f4=np.float32; gs=ndi.gaussian_filter; PX,LP=X.PX,X.LP; RHOS=(100.,112.,124.); TOPS=(0.,3.,6.,9.); TS=(6.,10.); SH=(.5,.7,.9); W2=(0.,5.); US=D2.US
def parts(h,top,t,on):
    """the two coarse changes: film with density nought over air (base), its slope with density, and the clearing over it"""
    ok=np.isfinite(h.face); f=np.where(ok,h.face,0).astype(f4); lv=FI.smooth_nan(f,ok,20/LP).astype(f4); z=np.arange(h.RHO.shape[0],dtype=f4)[:,None,None]; up=lv+top/PX; m=(gs(h.m.astype(f4),12/LP)*(gs(ok*1.,1.5)>.5)).astype(f4)*on; a=X.slab(z,(up-t/PX)[None],up[None])*m[None]; b=np.clip(X.slab(z,up[None],(up+30/PX)[None]),0,1)*m[None]; send=lambda q:X.machine(q.astype(f4),h.b[0],2*h.b[2],2*h.b[4],h.at,h.fat,h.sh); return send(a*(10.*h.GR[12.]-h.RHO)),send(a),send(np.where(h.RHO>X.AIR+15,X.AIR-h.RHO,0)*b)
def pattern(h,share,w2,seed):
    p=X.FORMS['sheet350']; r=np.random.default_rng([seed,350]); sh=h.m.shape; d,_=X.cracks(sh,p['L'],r); on=X.patches(sh,p['P'],share,r,0,h.m)/(1+np.exp(-np.clip((d-p['w']/2)/1.5,-60,60)))
    if w2: d,_=X.cracks(sh,60.,np.random.default_rng([seed,60])); on=on/(1+np.exp(-np.clip((d-w2/2)/1.5,-60,60)))
    return on.astype(f4)
def meas(h,V):
    fl=F.flat(V[:,8:168,8:168]); i=h.i&fl[1]; return D2.sums(F.step(fl[2],h.J,i),fl[3],i)
def scan():
    LB=json.load(open('out/BARE92.json')); q=json.load(open('out/F20_hosts.json')); Ms,_,big=C0.outlines(); r=np.random.default_rng(251); js=q['choose']+q['test']; O={}; t0=time.time(); jo=[int(big[r.integers(len(big))]) for _ in js]; S0=[]
    for n,(j,o) in enumerate(zip(js,jo)):
        h=C0.Host(LB,j,Ms[o]); h.GR[12.]=X.grain(h.RHO.shape,np.random.default_rng([j,12,n]),12.); S0.append(meas(h,h.C))
        for share in SH:
            for w2 in W2:
                on=pattern(h,share,w2,1400+n)
                for top in TOPS:
                    for t in TS:
                        b,s,c=parts(h,top,t,on)
                        for cl in (0.,1.):
                            for rho in RHOS: O.setdefault((share,w2,top,t,cl,rho),[]).append(meas(h,np.where(h.C>0,np.clip(np.rint(h.C+b+rho*s+cl*c),1,255),0).astype(np.uint8)))
        say(f'host {j}  {time.time()-t0:.0f}s, {time.process_time():.0f}s of processor'); np.savez('out/TUNE25.npz',keys=np.array(list(O)),S=np.array([O[k] for k in O],dtype=object if len({len(v) for v in O.values()})>1 else float),S0=np.array(S0),US=US)
def target():
    """real ink: strength, lost, alike by plane from depth24 (windings drawn again), brightness as the step across the border from edge24"""
    d=json.load(open('out/DEPTH24_real.json')); T={k:(np.array(d['marks'][k]),(np.array(d['range'][k][1])-np.array(d['range'][k][0]))/3.92) for k in ('strength','lost','alike')}; return T
FLOOR=dict(strength=.015,lost=.10,alike=.008,bright=.5); USE=dict(strength=(-2,-1,0,1,2,3),lost=(-1,0,1,2),alike=(-2,-1,0,1,2))
def misfit(M,T):
    z={k:{u:float((M[k][list(US).index(u)]-T[k][0][list(US).index(u)])/np.hypot(T[k][1][list(US).index(u)],FLOOR[k])) for u in USE[k]} for k in USE}; return sum(v*v for q in z.values() for v in q.values()),z
def show():
    z=np.load('out/TUNE25.npz',allow_pickle=True); K,S,S0=z['keys'],z['S'].astype(float),z['S0']; T=target(); e=json.load(open('out/EDGE24.json')); B=e['B']; M_=np.array(e['mean']); st=M_[:,3]-M_[:,6]; U_=e['U']; want=float(np.mean([st[U_.index(u)] for u in (0,1)])-np.mean([st[U_.index(u)] for u in (-3,-2,3,4)])); say(f'{len(S0)} hosts; real ink\'s step across the border by plane '+' '.join(f'{u:+d}:{x:+.2f}' for u,x in zip(U_,st))+f'; skin (0, 1) over its surroundings (-3, -2, 3, 4): {want:+.2f}'); n0=lambda s:s/s[:,:,:1]; ix=lambda us:[list(US).index(u) for u in us]; R=[]
    for g in sorted({tuple(k[:5]) for k in K}):
        rows=[(k[5],n0(S[x]).mean(0)) for x,k in enumerate(K) if tuple(k[:5])==g]; rows.sort(key=lambda q:q[0]); b0=n0(S0).mean(0); br=[(lambda b:b[ix((0,1))].mean()-b[ix((-2,3,4))].mean())(D2.marks(s,b0)['bright']) for _,s in rows]; rh=[q[0] for q in rows]; rho=float(np.interp(want,br,rh)) if br[0]<br[-1] else rh[1]; w=np.interp(rho,rh,range(3)); a=int(min(np.floor(w),1)); f=w-a; s=(1-f)*rows[a][1]+f*rows[a+1][1]; m=D2.marks(s,b0); c,zz=misfit(m,T); R.append((c,g,rho,m,zz))
    R.sort(key=lambda q:q[0]); n=sum(len(v) for v in USE.values()); say(f'misfit over {n} marks; share, second cracks um, top um, thickness um, clearing -> density')
    for c,g,rho,m,zz in R[:14]+[q for q in R if q[1]==(.7,0.,0.,10.,0.)]+R[-2:]: say(f'  {c:7.1f}  share {g[0]:.1f} w2 {g[1]:.0f} top {g[2]:+.0f} t {g[3]:.0f} clear {g[4]:.0f} -> {rho:.0f} | '+' | '.join(f'{k} '+' '.join(f'{m[k][list(US).index(u)]:+.2f}' for u in USE[k]) for k in USE))
    say('  real ink                                          | '+' | '.join(f'{k} '+' '.join(f'{T[k][0][list(US).index(u)]:+.2f}' for u in USE[k]) for k in USE)); say('  its error                                         | '+' | '.join(f'{k} '+' '.join(f'{T[k][1][list(US).index(u)]:5.2f}' for u in USE[k]) for k in USE)); json.dump([(c,g,rho) for c,g,rho,_,_ in R],open('out/TUNE25.json','w'))
if __name__=='__main__': dict(scan=scan,show=show)[sys.argv[1]]()
