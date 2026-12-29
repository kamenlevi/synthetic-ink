"""t49_fit.py SPEC.json NPATCH: like t43_fit.py, with two more marks: mean and variance (24 um smooth) of the skin's grey less what the sheet below explains (t47, t48), made less untouched; real ink +4.3 and +39 +-8. Misfit = sum over marks of ((made - real)/error)^2."""
import sys; sys.argv_=sys.argv; src=open('LABS/inkphysics/code/t43_fit.py').read(); exec(src.split("if __name__=='__main__':")[0])
ST0=stats
def stats2(V,sel,mid):
    o=ST0(V,sel,mid); top,bot=SF.faces(V,68.,mid); ok=np.isfinite(top)&(bot<V.shape[0]-14)&(top>6)&(bot-top>8); g=np.where(ok,bot,0); y,x=np.indices(ok.shape); w=lambda A,s:ndi.gaussian_filter(np.where(ok,A,0),s)/(ndi.gaussian_filter(ok*1.,s)+1e-3)
    def sl(um): r=0; [r:=r+(lambda zz,i:V[i,y,x]*(1-zz+i)+V[i+1,y,x]*(zz-i))(np.clip(g-u/2.399,0,len(V)-1.001),np.clip(g-u/2.399,0,len(V)-1.001).astype(int)) for u in um]; return r/len(um)
    a,d=w(sl((3,5.5,8)),5.),w(sl((14,18,22)),5.); q=sel&ok&(ndi.gaussian_filter(ok*1.,5)>.6); stats2.b=np.cov(a[q],d[q]) if stats2.b is None else stats2.b; b=stats2.b; e=a-b[0,1]/b[1,1]*(d-d[q].mean()); o['film']=[e[q].mean(),e[q].var()]; return o
sp=json.load(open(sys.argv[1])); n=int(sys.argv[2]); R={q:[] for q in sp}; t=time.time()
for l in S[1:1+2*n:2]:
    d=np.load(M.pf(l)); z=np.load(f'{CA}/{os.path.basename(M.pf(l))}'); F=d['F2']; h,w_=F.shape[1]//2*2,F.shape[2]//2*2; F=F[:,:h,:w_]; bot=np.kron(z['bot'],np.ones((2,2)))[:h,:w_]; sel=(z['lab']==0); mask=np.kron(sel,np.ones((2,2)))[:h,:w_]; mid=54.-z['sh'][0]*9.362/2.399; b0=SF.binned(F.astype(np.float32)); stats2.b=None; s0=stats2(b0,sel,mid); RHO=FI.matter2(F)[0]
    for q,par in sp.items(): D,_=FI.change(F,bot,mask,par,1,RHO); s1=stats2(b0+SF.binned(FI.to_fine(D)),sel,mid); R[q].append({k:np.array(s1[k])-np.array(s0[k]) for k in s0}|{'mass':D.sum(0)[mask>0].mean()*2.399*.944/9.362})
    print(l[0],f'{time.time()-t:.0f}s',file=sys.stderr,flush=True)
z=np.load('out/FINE.npz'); k=[int(np.flatnonzero(z['rel']==v)[0]) for v in rel]; A_=np.nanmean(z['A'],1)[:,0][:,k]; pr=np.nanmean(A_,0); pe=np.sqrt((np.nanstd(A_,0)/np.isfinite(A_).sum(0)**.5)**2+.5**2); f=lambda a,m='%+.2f':' '.join(m%v for v in a)
RE=dict(like=([-.06,-.10,-.13],[.02,.02,.03]),pow=([-.11,-.04,.07],[.05,.05,.07]),relief=([-.18,-.09,-.04],[.07,.08,.08]),dir=([-.07,-.06],[.025,.025]),film=([4.3,39.],[.9,8.]))
print('um below the face',*[f'{v*2.399:5.0f}' for v in rel],'| like skin/below 20-40 40-80 80-160 | skin power | relief <34 34-68 68-135 | direction | film mean, variance | mass | misfit profile, rest'); print('REAL INK         ',*[f'{v:5.1f}' for v in pr],'|',' | '.join(f(RE[q][0]) for q in RE)); print('  error          ',*[f'{v:5.1f}' for v in pe])
for q in sp: m={k_:np.nanmean([np.nanmean(r[k_],0) if k_=='prof' else r[k_] for r in R[q]],0) for k_ in R[q][0]}; mp=(((m['prof']-pr)/pe)**2).sum(); mr=sum((((np.array(m[k_])-RE[k_][0])/np.array(RE[k_][1]))**2).sum() for k_ in RE); print(f'{q:17s}',*[f'{v:5.1f}' for v in m['prof']],'|',' | '.join(f(m[k_]) for k_ in RE),f'| {m["mass"]:.1f} | {mp:.0f} {mr:.0f}')
