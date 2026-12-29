"""lab ink139 f449b.py <part> <parts>: the test page. One set of bare spots and one sheet height per letter for all three arms. Writes out/F449B_<part>.npz."""
import sys; sys.path.insert(0,'LABS/ink139/code'); from f449 import *
def at(V,F2,ys,xs): g=V[:,ys,xs].astype(np.float64).mean(1); return np.log(np.maximum(g,1e-6)),.5*np.log(np.maximum(F2[:,ys,xs].astype(np.float64).mean(1),1e-6)),g
def one(V,F2,bad,vz,ys,xs,mv):
    """outline px ys, xs (LIE place), arms at 0, -mv, +mv -> L, F (3 arms, 3 spots) x 17, G of spots, D"""
    A=[(0,0),(-mv[0],-mv[1]),mv]; Y=np.concatenate([ys+a for a,_ in A]); X=np.concatenate([xs+b for _,b in A]); p=(int(Y.min()),int(X.min())); k=np.zeros((Y.max()-p[0]+1,X.max()-p[1]+1),bool); k[Y-p[0],X-p[1]]=True; near,D=sites(p,k,bad,vz)
    if len(near)<2: return 'fewer than two bare spots'
    L=np.full((6,17),np.nan); F=L.copy(); G=[None]*3
    for i,(a,b) in enumerate(A): L[i],F[i],_=at(V,F2,ys+a,xs+b)
    for i,q in enumerate(near): L[3+i],F[3+i],G[i]=at(V,F2,ys+q[0]-p[0],xs+q[1]-p[1])
    h=np.full(3,np.nan)
    for i in range(3):
        o=[G[j] for j in range(3) if j!=i and G[j] is not None]
        if G[i] is not None: h[i]=surface(np.mean(np.asarray(o,np.float32),0))
    return dict(L=L,F=F,h=h,D=None if D is None else (D[0]-p[0],D[1]-p[1]))
def main(part,parts):
    md5(EX)=='2352c13689671780af5193c4699eb36a' or sys.exit('window list md5'); OPEN=[r['window'] for r in csv.DictReader(open(EX),delimiter='\t')]; f=f'{LB}/tratio2/out/TR2_LETTERS_i.npz'; md5(f).startswith('0c3bb45b') or sys.exit('letters md5'); z=np.load(f,allow_pickle=True); z={q:z[q] for q in z.files}; sel=np.isfinite(np.load(f'{LB}/tratio2/out/TR2_i.npz')['l4']); MV=json.load(open(f'{OUT}/MOVES_449.json')); W={w['win']:w for w in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; st=json.load(open(f'{PK}/STORES.json'))['stores']; C=[]; why={}; t9=time.time(); Z0=np.zeros((1024,1024),np.uint8)
    for n in OPEN[part::parts]:
        s,i=st[n][0],st[n][1]; V=rows(f'{PK}/sv_{s}.npy')(i); t=rows(f'{PK}/t_{s}.npy')(i); pap=np.unpackbits(rows(f'{PK}/pap_{s}.npy')(i),axis=-1).astype(bool)[:,:1024]
        for m in W[n]['mask']: pap[slice(None,128) if 'N' in m else slice(-128,None) if 'S' in m else slice(None),slice(None,128) if 'W' in m else slice(-128,None) if 'E' in m else slice(None)]=False
        vz=(V==0).mean(0).astype(np.float32); F2=np.stack([(lambda x: (x-cv2.GaussianBlur(x,(0,0),2.))**2)(x.astype(np.float32)) for x in V]); my,mx=MV[n]['move']; U=(t>=64)|(moved(t,my,mx,100)>=64)|(moved(t,-my,-mx,100)>=64); bad=cv2.dilate(U.astype(np.uint8),el).astype(bool)|~pap
        for q in np.flatnonzero(sel&(z['name'].astype(str)==n)):
            sh=z['kshape'][q]; k=np.unpackbits(np.asarray(z['K'][q],np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool); ys,xs=np.nonzero(k); ys,xs=ys+int(z['own'][q][0]),xs+int(z['own'][q][1]); u=np.ones(len(ys),bool)
            for a,b in ((0,0),(-my,-mx),(my,mx)): y,x=ys+a,xs+b; v=(y>=0)&(x>=0)&(y<1024)&(x<1024); v[v]=pap[y[v],x[v]]; u&=v
            w=lambda r: why.__setitem__(r,why.get(r,0)+1)
            if u.sum()<max(.8*len(ys),100): w('less than 80 % in the window in all arms'); continue
            ys,xs=ys[u],xs[u]
            if max(vz[ys+a,xs+b].mean() for a,b in ((0,0),(-my,-mx),(my,mx)))>=.01: w('empty px'); continue
            r=one(V,F2,bad,vz,ys,xs,(my,mx))
            if isinstance(r,str): w(r); continue
            C.append((q,'letter',r))
            if r['D'] is None: w('no far spot, no twin'); continue
            e=one(V,F2,bad,vz,ys+r['D'][0],xs+r['D'][1],(my,mx))
            if isinstance(e,str): w('twin: '+e); continue
            C.append((q,'twin',e))
    np.savez(f'{OUT}/F449B_{part}.npz',q=np.array([c[0] for c in C]),body=np.array([c[1] for c in C]),L=np.array([c[2]['L'] for c in C]),F=np.array([c[2]['F'] for c in C]),h=np.array([c[2]['h'] for c in C]),why=json.dumps(why)); print('part',part,'rows',len(C),why,round(time.time()-t9),'s',flush=True)
if __name__=='__main__': main(int(sys.argv[1]),int(sys.argv[2]))
