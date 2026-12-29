"""battery8.py cut | run | exam : PLAIN NUMBERS FOR WHAT THE NET LIKES (PHerc 0139, OPEN half of the windows only; spots as in trait7.py and trait7c.py: quiet bare, FALSE friends, TRUE loud spots on drawn ink). Numbers proposed by three fresh thinkers (texture, papyrus, nets), and plain ones beside them. Each is measured inside the spot (2 px in) and as its difference from the rest of the same .9 mm piece.
q = the fine pattern p, evened: p / root(local power over 6 px + 1); c, f = its waves over and under 6 px; top = depth -3 to 3 px.
run   for every number how often a FALSE and a TRUE spot stand above a quiet one (.5 = guessing); the bar = the best of all numbers when the kinds are dealt out by lot inside each winding, 300 times
exam  the known changes of the test page (form5.arms) done to the liked spots: does the number follow the net's own list of what is left?"""
import sys,json,time,os; mode=sys.argv[1]; sys.argv=['x','none']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,trait7 as T,form3 as F,form4 as A,patch as P; from scipy import ndimage as ndi,fft as sf
H=T.H; N=F.N; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; G=lambda a,s:gs(a,(0,s,s)); KF=np.hypot(np.fft.fftfreq(N)[:,None],np.fft.rfftfreq(N)[None]); lo=lambda a:sf.irfft2(sf.rfft2(a)*(KF<1/6),s=(N,N)).astype(f4); FILE=f'{H}/big/BATT_open.npz'
def cut():
    O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); WD=F.WD; key={('y139'+w[5],int(w[6])):i for i,w in enumerate(O)}; S,op=T.spots(); known={s[1] for s in S}; rest=sorted(i for i,w in enumerate(O) if WD.get(w[0]) in F.NEVER and i not in known); rr=np.random.default_rng(99); more=set(int(x) for x in rr.permutation(rest)[:(len(rest)+1)//2]); mine=lambda w:(w in op) if w in known else (w in more); v={p:np.load(f'{P.A}/y139{p}/v.npy',mmap_mode='r') for p in 'abcd'}; TT='DISK/Prizes/faint/'; C=[]; t=time.time()
    for a,mm in (('r1_a','r1_m'),('r3_a','r3_y139b_m'),('r3_a','r3_y139c_m')):
        z=np.load(TT+mm+'.npz'); pk='y139'+str(z['pack'])[-1]; Q=np.load(TT+a+'.npz')['p']; Q=Q[:322] if mm=='r3_y139b_m' else Q[322:] if mm=='r3_y139c_m' else Q
        for i in range(len(z['w'])):
            w=key.get((pk,int(z['w'][i])))
            if w is None or WD.get(O[w][0]) not in F.NEVER or not mine(w): continue
            g=A.lo(Q[i]); y,x=int(z['y'][i])-16,int(z['x'][i])-16
            if min(y,x)<0 or max(y,x)>1024-N: continue
            lb,c=ndi.label(gs(g,1.5)>-.2)
            if not c: continue
            n=np.bincount(lb.ravel()); n[0]=0; k=int(n.argmax())
            if n[k]<900: continue
            L=np.asarray(P.label(O[w][5],O[w][6]))[y+32:y+128,x+32:x+128]; s=lb==k; J=np.zeros((N,N),bool); J[32:128,32:128]=s
            if (L[s]==1).mean()>=.6: C.append((2,w,y,x,J))
    r=np.random.default_rng(12); cnt={}; U_=[]
    for j in r.permutation(len(C)):
        if cnt.get(C[j][1],0)<2: U_.append(C[j]); cnt[C[j][1]]=cnt.get(C[j][1],0)+1
    p_=[];s_=[];m_=[];g_=[];k_=[]
    for kind,w,y,x,J in [s for s in S if s[1] in op and s[0]<2]+U_:
        if min(y,x)<0 or max(y,x)>1024-N: continue
        fs,g,p,s,_=F.flat(np.asarray(v[O[w][5]][O[w][6]][:,y:y+N,x:x+N])); m=J&g
        if m.sum()<max(500,.5*J.sum()): continue
        p_.append(np.where(g,p,0).astype(np.float16)); s_.append(s[:,::4,::4].astype(np.float16)); m_.append(m); g_.append(g); k_.append((kind,w,WD[O[w][0]]))
    np.savez(FILE,p=np.array(p_),s=np.array(s_),m=np.array(m_),g=np.array(g_),k=np.array(k_)); k=np.array(k_)[:,0]; say(f'quiet {(k==0).sum()}, FALSE {(k==1).sum()}, TRUE {(k==2).sum()}  {time.time()-t:.0f}s')
def corr(a,b,i): x,y=a[...,i],b[...,i]; return float((x*y).mean()/np.sqrt((x*x).mean()*(y*y).mean()+1e-9))
def prep(p):
    """everything that is the same for every mask"""
    p=p.astype(f4); q=p/np.sqrt(G(p*p,6)+1); c=lo(q); f=q-c; cg=lambda a:(lambda g:g[1]+1j*g[0])(np.gradient(a,axis=(-2,-1))); gc,gf=cg(c),cg(f); return dict(p=p,q=q,c=c,f=f,gc=gc,gf=gf,gq=np.gradient(q,axis=(-2,-1)))
def turn(gc,gf,i): a,b=gc[...,i],gf[...,i]; w=np.abs(a)*np.abs(b); A_=(a/(np.abs(a)+1e-6))**2; B_=(b/(np.abs(b)+1e-6))**2; W=w.mean(-1); return float(((w*A_*B_.conj()).mean(-1)/W-(w*A_).mean(-1)*(w*B_).mean(-1).conj()/W**2).real.mean())
def flat_top(c,f,i): t=.7*c.std(); C=np.clip(c,-t,t); R=C-lo(C); return corr(f,R,i)
def numbers(d,s,i,K_):
    q,c,f,p=d['q'],d['c'],d['f'],d['p']; E=lambda a:float(a[...,i].mean()); O={}; top,u12=np.s_[0:7],np.s_[2:6]
    O['turn together']=turn(d['gc'][top],d['gf'][top],i); O['turn together, face']=turn(d['gc'][u12],d['gf'][u12],i); O['turn together, DEEP']=turn(d['gc'][8:14],d['gf'][8:14],i)
    O['turn, skin fine on body wide']=turn(d['gc'][4:7],d['gf'][1:4],i); O['flat tops']=flat_top(c[u12],f[u12],i); O['flat tops, DEEP']=flat_top(c[9:13],f[9:13],i)
    a,b=c[top],f[top]; O['flat tops, 4th order']=(E(b*a**3)-3*E(b*a)*E(a*a))/(E(b*b)**.5*E(a*a)**1.5)
    x=q[u12]; sg=np.sign(x); v=[]
    for dy,dx in ((3,0),(0,3),(2,2),(2,-2)): x1,s1=np.roll(x,(dy,dx),(1,2)),np.roll(sg,(dy,dx),(1,2)); v.append(E(sg*s1)-E(sg)*E(s1)-2/np.pi*np.arcsin(np.clip(corr(x,x1,i),-1,1)))
    O['sign keeps']=float(np.mean(v)); tt,bb=q[1:4],q[4:7]; O['faint kept, strong lost']=(E(tt*np.sign(bb))/E(np.abs(bb))-E(tt*bb)/E(bb*bb))*np.sqrt(E(bb*bb)/E(tt*tt))
    gy,gx=d['gq'][0][top],d['gq'][1][top]; Q=q[top]; J=lambda g:E(np.abs(g))/E(np.abs(Q))*np.sqrt(E(Q*Q)/E(g*g)); O['jumps along x']=J(gx); O['jumps along y']=J(gy); O['corners']=(E(gx**2*gy**2)-E(gx**2)*E(gy**2)-2*E(gx*gy)**2)/(E(gx**2)*E(gy**2)); dl=Q[2:]-Q[:-2]; O['layer change in patches']=E(np.abs(dl))/E(np.abs(Q))*np.sqrt(E(Q*Q)/E(dl*dl))
    T_,B_=q[2:4].mean(0),q[5:8].mean(0); g3=lambda a:gs(a,3.); cc=g3(T_*B_)/np.sqrt(g3(T_*T_)*g3(B_*B_)+1e-6); O['tie top-body']=float(cc[i].mean()); O['tie in patches']=float(cc[i].var())
    r_=lambda z:(lambda a,b:G((a[0]*b[0]+a[1]*b[1])[None],1.5)[0]/np.sqrt(G((a[0]**2+a[1]**2)[None],1.5)[0]*G((b[0]**2+b[1]**2)[None],1.5)[0]+1e-6))(np.gradient(z[2:4].mean(0)),np.gradient(z[5:8].mean(0))); rs,rw=r_(f),r_(c); O['runs on below, spot by spot']=float((rs*rw)[i].mean()-rs[i].mean()*rw[i].mean())
    mm=(G(q[2:6],1.)>0)*1.; qd=mm[:,1:,1:]+mm[:,1:,:-1]+mm[:,:-1,1:]+mm[:,:-1,:-1]; e_=np.pad((qd==1)*1.-(qd==3)*1.,((0,0),(0,1),(0,1))); O['islands, bright less dark']=E(e_); O['islands, either']=float(np.abs(e_[...,i].mean(-1)).mean())
    S2,W2,Q2=f[u12]**2,c[u12]**2,np.abs(d['gc'][u12])**2; O['thin lines, not steps']=E(S2*W2)/(E(S2)*E(W2))-E(S2*Q2)/(E(S2)*E(Q2)); R=lambda X:(lambda t:(lambda C:C-lo(C))(np.clip(X,-t,t)))(.7*X.std()); FT,FB,WT,WB=f[2:4].mean(0),f[5:7].mean(0),c[2:4].mean(0),c[5:7].mean(0); O['upright rims']=.5*(corr(FT,R(WB[None])[0],i)+corr(FB,R(WT[None])[0],i))
    O['kurtosis']=E(x**4)/E(x*x)**2; O['skewness']=E((x-E(x))**3)/E(x*x)**1.5; O['FOUND AGAIN (the lead)']=T.found(p,i,K_)[0]; O['stripes at the face']=(lambda a,b:(a-b)/(a+b))(E(gy[3:5]**2),E(gx[3:5]**2)); O['neighbours alike 0,1']=corr(p[3],p[4],i); O['neighbours alike -1,1']=corr(p[2],p[4],i); O['neighbours alike 1,3']=corr(p[4],p[6],i); rm=lambda a:.5*np.log((a[...,i]**2).mean()+1e-6); O['strength at the face']=rm(p[2:6]); O['strength outside']=rm(p[0:2]); O['strength, top over body']=rm(p[2:5])-rm(p[7:10]); O['share of fine waves']=E(f[u12]**2)/E(q[u12]**2); lr=np.log(np.sqrt(G(p[2:6]**2,6)+1)); O['patches of strength']=float(lr[...,i].var(-1).mean())
    si=i[::4,::4]; sl=s[...,si].mean(-1) if si.any() else np.full(len(s),np.nan); O['grey outside']=float(sl[0]); O['grey at 1 px']=float(sl[4]); O['grey at 4 px']=float(sl[7]); O['grey at 9 px']=float(sl[12]); O['steepness of the face']=float(sl[4]-sl[1]); return O
def table(both=True):
    z=np.load(FILE); K_,_=T.guess(); k=z['k']; X=[]; t=time.time(); inner=A.BOX
    for j in range(len(k)):
        d=prep(z['p'][j]); s=z['s'][j].astype(f4); m,g=z['m'][j],z['g'][j]; i=F.er(m); rest_=g&inner&~ndi.binary_dilation(m,iterations=6); a=numbers(d,s,i,K_); b=numbers(d,s,rest_,K_) if rest_.sum()>800 else {n:np.nan for n in a}; X.append([a[n] for n in a]+[a[n]-b[n] for n in a])
        if j%40==0: say(f'{j} {time.time()-t:.0f}s')
    nm=list(a)+['DIFF '+n for n in a]; np.savez(f'{H}/out/BATT_open_numbers.npz',X=np.array(X,float),k=k,names=np.array(nm)); return np.array(X,float),k,nm
def aucs(X,kind,c): 
    from scipy.stats import rankdata; q,f=kind==0,kind==c; o=np.full(X.shape[1],np.nan)
    for n in range(X.shape[1]):
        a,b=X[f,n],X[q,n]; a,b=a[np.isfinite(a)],b[np.isfinite(b)]
        if len(a)>5 and len(b)>20: r=rankdata(np.r_[a,b]); o[n]=(r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
    return o
def run():
    X,k,nm=table(); kind,wd=k[:,0],k[:,2]; a,b=aucs(X,kind,1),aucs(X,kind,2); joint=np.where((a-.5)*(b-.5)>0,np.minimum(abs(a-.5),abs(b-.5)),0); r=np.random.default_rng(8); best=[];bj=[]
    for _ in range(300):
        q=kind.copy(); [q.__setitem__(np.flatnonzero(wd==w),r.permutation(kind[wd==w])) for w in np.unique(wd)]; a_,b_=aucs(X,q,1),aucs(X,q,2); best.append(np.nanmax(abs(a_-.5))); bj.append(np.nanmax(np.where((a_-.5)*(b_-.5)>0,np.minimum(abs(a_-.5),abs(b_-.5)),0)))
    say(f'quiet {(kind==0).sum()}, FALSE {(kind==1).sum()}, TRUE {(kind==2).sum()}; {len(nm)} numbers. THE BAR (best of all by lot, 95 of 100): one kind {.5+np.percentile(best,95):.2f} or {.5-np.percentile(best,95):.2f}; both kinds the same way {.5+np.percentile(bj,95):.2f}'); say('share of pairs in which the liked spot stands above a quiet one:   FALSE   TRUE   (and TRUE above FALSE)'); from scipy.stats import rankdata
    def tf(n): x,y=X[kind==1,n],X[kind==2,n]; x,y=x[np.isfinite(x)],y[np.isfinite(y)]; return T.auc(x,y)
    for n in np.argsort(-joint)[:22]: say(f'  {nm[n]:36s} {a[n]:.2f}  {b[n]:.2f}  ({tf(n):.2f})')
    say('best for telling TRUE from FALSE:'); v=np.array([tf(n) for n in range(len(nm))]); [say(f'  {nm[n]:36s} TRUE above FALSE {v[n]:.2f}   (FALSE {a[n]:.2f}, TRUE {b[n]:.2f} against quiet)') for n in np.argsort(-abs(v-.5))[:10]]; vb=[]
    for _ in range(300): q=kind.copy(); s=np.flatnonzero(kind>0); [q.__setitem__(s[wd[s]==w],r.permutation(kind[s[wd[s]==w]])) for w in np.unique(wd[s])]; vb.append(max(abs(T.auc(X[q==1,n][np.isfinite(X[q==1,n])],X[q==2,n][np.isfinite(X[q==2,n])])-.5) for n in range(len(nm))))
    say(f'  the bar for that: {.5+np.percentile(vb,95):.2f}')
if __name__=='__main__' or mode in ('cut','run'): dict(cut=cut,run=run)[mode]()
