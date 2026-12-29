"""lab ink139 sides0500.py: geometry only; the checker's offs/side.py idea on all 46 pieces of 0500P2. v = common direction the layers run in, h = height along v, (a, b) the slab's plane. In each 400 x 400 px place, for each piece: h at the middle and the stronger bend of a quadratic fit (px per (1000 px)^2; + = hollow side towards v = as in 0139). A core between two sheets would show as + below it and - above it at the same place."""
import sys; sys.argv=['x']; src=open('LABS/ink139/code/allpieces.py').read().rsplit('\nmain()',1)[0]; exec(src); T=[s for s in S if s['sample']=='PHerc0500P2']; D={}; N=[]; low=[]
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
P=[(c,np.array([[q[0],q[1]] for q in L])) for c,L in C.items() if len(L)>=3]; print('places with 3 or more sheets',len(P),'of',len(C)); ag=[]; cr=[]; two=[]
for c,A in P:
    A=A[np.argsort(A[:,0])]; s=np.sign(A[:,1]); st=abs(A[:,1])>150        # bends weaker than a radius of 6.7 px-thousand say nothing
    if st.sum()>=3: B=A[st]; m=abs(np.sign(B[:,1]).mean())/2+.5; ag.append((m,len(B),np.sign(B[:,1]).sum(),np.ptp(B[:,0])))
    if st.sum()>=3 and np.ptp(A[st][:,0])>0 and len(set(np.sign(A[st][:,1])))==2:
        B=np.sign(A[st][:,1]); k=[((B[:i]>0).sum()+(B[i:]<0).sum())/len(B) for i in range(1,len(B))]; two.append((c,round(max(k),2),len(B),int((B>0).sum()),[int(z) for z in A[st][:,0]],[int(z) for z in A[st][:,1]]))
g=np.array(ag); print('places with 3 or more clearly bent sheets',len(g),'| all bend the same way in',int((g[:,0]==1).sum()),'| hollow towards v (as 0139):',int(((g[:,0]==1)&(g[:,2]>0)).sum()),'away from v:',int(((g[:,0]==1)&(g[:,2]<0)).sum()),'| mean share of the majority %.2f; sheets a place, median %d, spread of heights median %d px'%(g[:,0].mean(),np.median(g[:,1]),np.median(g[:,3])))
print('mixed places: share fitting "core between" (hollow up below, down above), sheets, heights, bends'); [print(t) for t in sorted(two,key=lambda t:-t[1])]
# how the sheets lie: height range of all pieces at one place, and order of pieces that share places
hh=[np.ptp(A[:,0]) for _,A in P]; print('thickness of the stack at a place: median %d, largest %d px'%(np.median(hh),max(hh))); con={k:set() for k in D}
for c,L in C.items():
    for q in L: con[q[2]]|={r[2] for r in L}
seen=set(); st=[next(iter(D))]
while st:
    k=st.pop()
    if k in seen: continue
    seen.add(k); st+=list(con[k]-seen)
print('pieces joined to each other by shared places',len(seen),'of',len(D),'| not joined',[k for k in D if k not in seen])
