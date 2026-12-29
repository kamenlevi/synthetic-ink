p='LABS/sameink/ink211/lay8.py'; s=open(p).read()
new='''CUT=float(os.environ.get('CUT',2.5)); BEND=int(os.environ.get('BEND',0))
def stack(T,T2,c,ff,m,r):
    """NEW INK, third way (ablink.py: the only mixture the net sees like whole ink): two inks lie one over the other as no scan has them: down to CUT px below the face the one, deeper the other; no column is any real column. With BEND=1 each half is first bent along a field of its own"""
    if BEND: T,T2=bent(T,c,ff,m,r),bent(T2,c,ff,m,r)
    n=G(c.astype(f4),3.)+1e-3; nf=lambda V:np.where(c[None],V,np.stack([G(a*c,3.) for a in V])/n[None]).astype(f4); a,b=nf(T),nf(T2); z=np.arange(17,dtype=f4)[:,None,None]; up=1/(1+np.exp((ff[None]-z-CUT)/.7)); W=(up*b+(1-up)*a).astype(f4); lt,Et=L.about(K.sheet(np.clip(a,1,255),ff),m)
    for _ in range(2): l,E=L.about(K.sheet(np.clip(W,1,255),ff),m); W=L.refit(W,ff,l,E,lt,Et)
    return np.where(c[None],W,0).astype(f4)
'''
assert "def stack(" not in s
s=s.replace("def fuse(T,T2,c,ff,m):",new+"def fuse(T,T2,c,ff,m):",1)
s=s.replace("if kind in ('new','fuse'):","if kind in ('new','fuse','stack'):").replace("T=(add if kind=='new' else fuse)(T,T2,c1,ff,m&c1); got=c1","T=stack(T,T2,c1,ff,m&c1,r) if kind=='stack' else (add if kind=='new' else fuse)(T,T2,c1,ff,m&c1); got=c1")
assert s.count("stack(T,T2,c1,ff,m&c1,r)")==1; open(p,'w').write(s); import ast; ast.parse(s); print('ok')
