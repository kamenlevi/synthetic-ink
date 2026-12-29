"""calib.py: ONE MEND of the plates laid from the coarse scan alone: they came out too bright by half (26 Dec, 03:00). Density and grain are chosen on ten patches the skin's rule never saw, by the seven marks of real ink (sheet21.targets), and looked at on six others. No net, no label but the outlines' form. Patches whose square lies within 24 voxels of a closed sheet (12, 19) are left out."""
import sys,time,json; sys.path[:0]=['LABS/inkphysics/plates','LABS/inkphysics/code']; sys.argv=['x','none']; import numpy as np,plates as Q
import sheet21 as S,choose10 as C0,form3 as F; A=C0.A
H=F.H; LB=json.load(open(f'{H}/out/BARE92.json')); Ms,_,big=C0.outlines(); R=S.real(); KEYS=S.KEYS; TOL=S.TOL(R); T=time.time(); say=lambda *a:print(*a,flush=True)
HO=dict(choose=[14,36,37,40,41,47,48,89,91,92],test=[4,9,10,11,20,59]); RHO=(82.,92.,102.,112.); TEX=(10.,24.); D={}
for part,js in HO.items():
    r=np.random.default_rng(dict(choose=271,test=272)[part]); S0=[];K0=[];SS={}
    for j in js:
        V=np.load(C0.pf(LB[j]))['C'][6:23][:,8:168,8:168].copy(); f0=F.flat(V); G=Q.ground(V)
        for o in r.permutation(big)[:2]:
            J=Ms[int(o)]; i=F.er(J&A.BOX&f0[1])
            if i.sum()<400: continue
            E=F.er(J&A.BOX)&(V.min(0)>0); S0.append(C0.sums(F.step(f0[2],J,i),f0[3],i)); S0[-1]=S0[-1]/S0[-1][0]; K0.append((E&f0[1]).sum()/E.sum()); b,g,s,cov=Q.change(G,J&G['good'],r); u=J&(cov>.5)
            for t in TEX:
                for q in RHO+(None,):
                    d=Q.mix(b,g,s,J,q is None,dict(tex=t,rho=q or 0.)); W=np.where(V>0,np.clip(np.rint(V+d),1,255),0).astype(np.uint8); f=F.flat(W); k=i&f[1]; a=C0.sums(F.step(f[2],J,k),f[3],k); SS.setdefault((q,t),[]).append((a/a[0],(E&f[1]).sum()/E.sum()))
        say(f'{part} patch {j}  {time.time()-T:.0f}s, {time.process_time():.0f}s of processor')
    D[part]={q:dict(C0.marks(sum(x[0] for x in v),sum(S0)),kept=float(np.mean([x[1] for x in v])/np.mean(K0))) for q,v in SS.items()}; say(f'{part}: {len(S0)} places')
off=lambda m:{k:(m[k]-R[k][0])/TOL[k] for k in KEYS}; bad=lambda m:max(abs(v) for v in off(m).values()); sq=lambda m:float(np.mean([v*v for v in off(m).values()]))
say('real ink          '+' '.join(f'{k} {R[k][0]:+.2f}' for k in KEYS))
for part in HO:
    say(part.upper()+': (density, grain): the seven marks; farthest in allowed widths, mean square')
    for q,m in sorted(D[part].items(),key=lambda x:sq(x[1])): say(f'  {str(q):14s} '+' '.join(f'{k} {m[k]:+.2f}' for k in KEYS)+f'   {bad(m):.2f} {sq(m):.2f}'+('  KEEPS ALL' if bad(m)<=1 else ''))
w=min((q for q in D['choose'] if q[0]),key=lambda q:sq(D['choose'][q])); say(f'CHOSEN on the first ten: density {w[0]:g}, grain {w[1]:g}; on the six others farthest {bad(D["test"][w]):.2f}, mean square {sq(D["test"][w]):.2f}; its twin without matter there: '+' '.join(f'{k} {D["test"][(None,w[1])][k]:+.2f}' for k in KEYS)); json.dump(dict(chosen=w,choose={str(k):v for k,v in D['choose'].items()},test={str(k):v for k,v in D['test'].items()}),open('LABS/inkphysics/plates/CALIB.json','w'))
