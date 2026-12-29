D='LABS/sameink/ink211/'
t=open(D+'lay5.py').read(); a=t.index("def pick(T,u,at):")
t=t[:a]+'''def prep4(g,i,j,D,sg=14.,rounds=2):
    """as prep3, but layer by layer through the WHOLE stack (ablate.py: the layers deep behind and far above the face, which the fit by depth left out, cost most of the loss). The bent place has the piece's own smooth face, so layer z of the one is layer z of the other"""
    A,ff,ok=prep2(g,i,j,D,1)
    if A is None: return A,ff,ok
    X,R,f,lv,E,q=D.get(j); full=(X>0).all(0); b=around(R,full).astype(f4); o=ok.astype(f4); xf=X.astype(f4); nb,no=G(b,sg),G(o,sg)+1e-3; c=nb/(nb+.015); loc=lambda a,m,n:G((a*m).astype(f4),sg)/(n+1e-3); bX=L.bands(xf)[0]; near3=lambda e:np.stack([e[max(0,k-1):k+2].mean(0) for k in range(17)]); eX=[near3(np.stack([loc(v[k]**2,b,nb) for k in range(17)])) for v in bX]; lX=np.stack([loc(v,b,nb) for v in xf]); hx,kx=hp(xf); hx=np.clip(hx,-5,5); kb=b*kx; rx=loc(hx*hx,kb,G(kb,sg)); cx=G(kb,sg)/(G(kb,sg)+.015)
    for n in range(rounds):
        h,k=hp(A); h=np.clip(h,-5,5); ko=o*k; ra=loc(h*h,ko,G(ko,sg)); t=np.exp(cx*.5*np.clip(np.log(rx+.02)-np.log(ra+.02),-1.,1.6)); A=S.slid(A,((t-1)*h*ok).astype(f4))
        A=A+np.stack([c*(lX[k]-loc(A[k],o,no)) for k in range(17)]); bd,lo=L.bands(A.astype(f4)); W=lo
        for v,e in zip(bd,eX): W=W+v*np.clip(np.exp(c[None]*.5*(np.log(e+.05)-np.log(near3(np.stack([loc(v[k]**2,o,no) for k in range(17)]))+.05))),.5,2.2)
        A=W.astype(f4)
    return A,ff,ok
'''+t[a:]
open(D+'lay5.py','w').write(t)
v=open(D+'lay7.py').read(); a=".get(os.environ.get('PREP','3'),M5.prep3)"; assert v.count(a)==1; v=v.replace(a,".get(os.environ.get('PREP','4'),M5.prep4)"); open(D+'lay7.py','w').write(v)
s=open(D+'ablate.py').read()
s=s.replace("'other layers from home']","'other layers from home','ALL LAYERS FITTED']").replace("W.append([L.u8(v)[:16,16:144,16:144] for v in (xf,*far,c1,c2,c3,c4)])","P4,_,_=M5.prep4(g,i,j,D); c5=mix(xf,P4,13); W.append([L.u8(v)[:16,16:144,16:144] for v in (xf,*far,c1,c2,c3,c4,c5)])"); open(D+'ablate.py','w').write(s); print('ok')
