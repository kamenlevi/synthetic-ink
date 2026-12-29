"""lab ink139 overlap449.py: geometry only. Share of each letter's px that lies on itself / on any label ink after the window's move, and the share of TR2's own bare spot N1 that lies on ink once the label is moved."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from f449 import *
z=np.load(f'{LB}/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True); z={q:z[q] for q in z.files}; sel=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); MV=json.load(open(f'{OUT}/MOVES_449.json')); st=json.load(open(f'{PK}/STORES.json'))['stores']; A=[]
for n in sorted(MV):
    t=rows(f'{PK}/t_{st[n][0]}.npy')(st[n][1])>=128; dy,dx=MV[n]['move']; T=moved(t,dy,dx,False)
    for q in np.flatnonzero(sel&(z['name'].astype(str)==n)):
        k=np.unpackbits(np.asarray(z['K'][q],np.uint8))[:int(np.prod(z['kshape'][q]))].reshape(z['kshape'][q]).astype(bool); h,w=k.shape; s=np.zeros_like(k)
        if h>dy and w>dx: s[:h-dy,:w-dx]=k[dy:,dx:]
        g=lambda p: T[p[0]:p[0]+h,p[1]:p[1]+w][k].mean(); A.append((q,(k&s).sum()/k.sum(),g(z['own'][q]),g(z['near'][q][0]),k.sum()))
A=np.array(A); np.save(f'{OUT}/OVERLAP_449.npy',A); print('letters',len(A)); [print(n,'mean %.3f median %.3f p10 %.3f p90 %.3f'%(A[:,j].mean(),*np.percentile(A[:,j],(50,10,90)))) for j,n in ((1,'share of the filed outline on its own ink'),(2,'share of it on any ink'),(3,'share of the filed bare spot N1 on ink'))]; import collections; pl=z['place'].astype(str)[A[:,0].astype(int)]; u=sorted(set(pl)); f=lambda j: sum(np.sqrt((pl==x).sum())*A[pl==x,j].mean() for x in u)/sum(np.sqrt((pl==x).sum()) for x in u); print('filed estimator: outline on ink %.3f, N1 on ink %.3f'%(f(2),f(3)))
