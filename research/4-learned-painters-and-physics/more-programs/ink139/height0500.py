"""lab ink139 sides0500.py: geometry only; the checker's offs/side.py idea on all 46 pieces of 0500P2. v = common direction the layers run in, h = height along v, (a, b) the slab's plane. In each 400 x 400 px place, for each piece: h at the middle and the stronger bend of a quadratic fit (px per (1000 px)^2; + = hollow side towards v = as in 0139). A core between two sheets would show as + below it and - above it at the same place."""
import sys; sys.argv=['x']; src=open('LABS/ink139/code/allpieces.py').read().rsplit('\nmain()',1)[0]; exec(src); T=[s for s in S if s['sample']=='PHerc0500P2']; SGN={q['seg']:q['long'][15:40] for q in T}; D={}; N=[]; low=[]
with TP(8) as ex:
    for s,e,M in ex.map(one,T): x,_,_,n=geo(M); D[s['seg']]=('wrap' in s['long'],x); N.append(np.median(n,0)); D[s['seg']]+=(n,)
v=np.mean(N,0); v/=np.linalg.norm(v); e1=np.cross(v,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(v,e1); same=[float((q[2]@v>0).mean()) for q in D.values()]; print('common direction',v.round(3),'| share of nodes facing that way: lowest piece %.3f, median %.3f; pieces under .95:'%(min(same),np.median(same)),[(k,round(a,2)) for k,a in zip(D,same) if a<.95])
C={}
for k,(wr,x,n) in D.items():
    a,b,h=x@e1,x@e2,x@v; ca,cb=np.floor(a/400).astype(int),np.floor(b/400).astype(int)
    for c in set(zip(ca.tolist(),cb.tolist())):
        q=(ca==c[0])&(cb==c[1])
        if q.sum()<120: continue
        u,w,H=(a[q]-400*c[0]-200)/1000,(b[q]-400*c[1]-200)/1000,h[q]
        if np.ptp(u)<.3 or np.ptp(w)<.3: continue
        A=np.c_[np.ones(len(u)),u,w,u*u,u*w,w*w]; W=np.ones(len(u))
        for _ in range(8): f=np.linalg.lstsq(A*W[:,None],H*W,rcond=None)[0]; r=H-A@f; W=1/np.sqrt(1+(r/(1.5*np.median(abs(r))+1e-6))**2)
        ev=np.linalg.eigvalsh([[2*f[3],f[4]],[f[4],2*f[5]]]); C.setdefault(c,[]).append((f[0],ev[np.argmax(abs(ev))],k,wr))
# height of each piece in the stack: least squares, one height per piece and one level per place
K=sorted(D); ix={k:i for i,k in enumerate(K)}; cs=[c for c in C if len(C[c])>=2]; rows=[(ix[q[2]],j,q[0]) for j,c in enumerate(cs) for q in C[c]]; A=np.zeros((len(rows)+1,len(K)+len(cs))); y=np.zeros(len(rows)+1)
for r,(i,j,h) in enumerate(rows): A[r,i]=1; A[r,len(K)+j]=1; y[r]=h
A[-1,:len(K)]=1; f=np.linalg.lstsq(A,y,rcond=None)[0]; res=y[:-1]-(A@f)[:-1]; hz=f[:len(K)]; n=np.array([sum(1 for t in rows if t[0]==i) for i in range(len(K))]); o=np.argsort(hz); hz=hz-np.median(hz[n>0])
with open(O.replace('out/','')+'HEIGHT_0500P2.tsv','w') as g:
    g.write('piece\tname\theight_px_along_the_layers\tplaces\tspread_px\n')
    for i in o:
        e=[res[r] for r,t in enumerate(rows) if t[0]==i]; g.write(f"{K[i]}\t{SGN[K[i]]}\t{'' if n[i]==0 else round(hz[i])}\t{n[i]}\t{round(float(np.std(e))) if e else ''}\n")
print(open(O.replace('out/','')+'HEIGHT_0500P2.tsv').read())
