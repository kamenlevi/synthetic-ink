D='LABS/sameink/ink211/'
s=open(D+'lay3.py').read()
new='''HG=[slice(0,4),slice(4,8),slice(8,13)]
def fields(P):
    """what the papyrus is like beyond greys and grain: per place products whose means give peaks, lean and run of the pattern and how alike neighbouring layers are"""
    F=np.stack([a-G(a,1.5) for a in P]); H=np.stack([G(a,1.5)-G(a,5.) for a in P]); gy=lambda A:np.diff(A,axis=1,append=A[:,-1:])**2; gx=lambda A:np.diff(A,axis=2,append=A[:,:,-1:])**2; n2=lambda A:np.concatenate([A[2:]*A[:-2],A[-2:]*A[-4:-2]]); o=[]
    for g in HG: o+=[(F[g]**2).mean(0),(F[g]**4).mean(0),(H[g]**2).mean(0),(H[g]**3).mean(0),(H[g]**4).mean(0),gy(F)[g].mean(0),gx(F)[g].mean(0),gy(H)[g].mean(0),gx(H)[g].mean(0),n2(F)[g].mean(0),n2(H)[g].mean(0)]
    return np.stack(o)
def kinds(m):
    """means of fields() [33, ...] -> [21, ...] measures"""
    o=[]
    for k in range(3): a=m[11*k:11*k+11]+1e-3; o+=[np.log(a[1]/a[0]**2),a[3]/np.abs(a[2])**1.5,np.log(np.abs(a[4])/a[2]**2),np.log(np.abs(a[6]/a[5])),np.log(np.abs(a[8]/a[7])),a[9]/a[0],a[10]/a[2]]
    return np.stack(o)
def ground4():
    z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; n=(112,112); bx=lambda a:cv2.boxFilter(a.astype(np.float64),-1,n,normalize=False,borderType=cv2.BORDER_CONSTANT); Q=[]
    for V,f,ok in zip(g['V'],g['f'],g['ok']): P=K.sheet(V,np.where(ok&(f>1),f,f[ok].mean())); P=np.where(ok,P,(P*ok).sum((1,2),keepdims=True)/ok.sum()).astype(f4); w=bx(ok)+1e-6; Q.append(kinds(np.stack([bx(a*ok)/w for a in fields(P)])))
    Q=np.stack(Q); np.savez(B+'GROUND4.npz',q4=Q[g['tile'],:,g['y']+80,g['x']+80].astype(f4)); print('ground4',Q.shape)
def kinds_of(X,f,m):
    P=K.sheet(X,f); P=np.where(m,P,(P*m).sum((1,2),keepdims=True)/max(1,m.sum())).astype(f4); return kinds(fields(P)[:,m].mean(1))
'''
assert "def fields(P)" not in s
s=s.replace("class Donors:",new+"class Donors:",1)
a="w=np.r_[np.full(4,1.),np.full(16,1.),2.,2.]; d=(((gr['q']-q)/sd*w)**2).sum(1)"; assert s.count(a)==1
s=s.replace(a,a+"; d=d+(HW*np.clip((gr['q4']-q4)/(gr['q4'].std(0)+1e-3),-4,4)**2).sum(1) if q4 is not None and 'q4' in gr else d")
s=s.replace("def host(gr,q,used,r,best=6,skip=()):","HW=float(os.environ.get('HW',.7))\ndef host(gr,q,used,r,best=6,skip=(),q4=None):",1)
s=s.replace("    if a[1]=='ground': ground()","    if a[1]=='ground': ground()\n    elif a[1]=='ground4': ground4()"); open(D+'lay3n.py','w').write(s)
v=open(D+'lay7.py').read(); i=v.rindex("def make(kind,tag"); h,t=v[:i],v[i:]
t=t.replace("g={k:z[k] for k in z.files}; D=L.Donors(place)","g={k:z[k] for k in z.files}; g['q4']=np.load(B+'GROUND4.npz')['q4']; D=L.Donors(place)",1)
assert t.count("L.host(g,q,used,r")==3; t=t.replace("L.host(g,q,used,r)","L.host(g,q,used,r,q4=q4)").replace("L.host(g,q,used,r,best=20)","L.host(g,q,used,r,best=20,q4=q4)").replace("L.host(g,q,used,r,best=8,","L.host(g,q,used,r,best=8,q4=q4,")
b="wn=D.z['win'][j].split('|'); done=None"; assert t.count(b)==1; t=t.replace(b,b+"; q4=L.kinds_of(X,f,M5.around(R,full))")
x=(h+t).replace('import lay3 as L,lay5 as M5','import lay3n as L,lay5 as M5',1); assert 'lay3n' in x; open(D+'lay8.py','w').write(x)
import ast; ast.parse(s); ast.parse(h+t); print('ok')
