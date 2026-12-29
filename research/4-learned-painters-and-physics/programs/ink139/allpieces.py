"""lab ink139 allpieces.py: geometry only (public meshes and transforms; no scan value, no label value). For every READERWORK8-TRAIN piece of 0139, 0814, 0500P2:
(1) where the public label maps lie on the 9.362 um canvas: half-cell offset 10(1 - f/9.362) minus the rest of the organisers' second registration (r2) against the first (r1), px down / right; median over the piece, 5-95 %, and the same rest along the sheet's normal in layers;
(2) which side of the piece faces the scroll's axis: unit normal n = rows x columns of the mesh (grid step down x step right); the axis point c(z) = a + b z is fitted from all pieces' normals of the scroll; share of nodes with n pointing to the axis.
Meshes are read in memory; only a table is written."""
import sys,json,io,numpy as np,tifffile; sys.path.insert(0,'LABS/ink139/code'); from cause import T2,aff,inv; from s3 import get,ls; from concurrent.futures import ThreadPoolExecutor as TP
O='LABS/ink139/out/'; S=[s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['split']=='TRAIN']; V={'PHerc0139':None,'PHerc0814':None,'PHerc0500P2':None}
A9,A1=aff('T_24to9_r1.json'),aff('T_1to24_r1.json'); B9,B1=T2('T_24to9_r2.json'),T2('T_1to24_r2.json'); T8,U8=aff('T0814_PLACE-to-PLACE-r1.json'),T2('T0814_PLACE-to-PLACE-r2.json'); P1,P2_=aff('T_P2_r1.json'),T2('T_P2_r2.json')
def mesh(s):
    import re; v=re.search(r'volume-(\d{14})',s['sv']).group(1); b=f"{s['sample']}/segments/{s['long']}/mesh/{s['seg']}-on-{v}-9.362um.tifxyz/"; return np.stack([tifffile.imread(io.BytesIO(get(b+a+'.tif'))) for a in 'xyz'],-1).astype(np.float64)
def one(s):
    try: M=mesh(s)
    except Exception as e: return s,repr(e)[:90],None
    return s,None,M
def geo(M):
    ok=(M>0).all(-1); m=M.copy(); m[~ok]=np.nan; gy,gx=np.gradient(m,20.,axis=0),np.gradient(m,20.,axis=1); n=np.cross(gy,gx); n/=np.linalg.norm(n,axis=-1,keepdims=True); g=ok&np.isfinite(n).all(-1)&np.isfinite(gy).all(-1); return M[g],gy[g],gx[g],n[g]
def main():
    G={}; rng=np.random.default_rng(0); nb=0
    with TP(8) as ex:
        for s,e,M in ex.map(one,S):
            if e: print('NOT READ',s['sample'],s['seg'],e); continue
            nb+=M.size*4; x,gy,gx,n=geo(M); i=rng.permutation(len(x))[:1200]; G[s['sample'],s['seg']]=(x[i],gy[i],gx[i],n[i],len(x))
    print('pieces',len(G),'MB read (at most)',round(nb/1e6)); R={}
    for sc in V:
        K=[k for k in G if k[0]==sc]; x=np.concatenate([G[k][0][:400] for k in K]); n=np.concatenate([G[k][3][:400] for k in K]); w=np.ones(len(x)); c=None
        for _ in range(30):    # point nearest to all normal lines in the cross-section, moving linearly with z; robust weights
            u=n[:,:2]/np.linalg.norm(n[:,:2],axis=1,keepdims=True); p=np.c_[-u[:,1],u[:,0]]; z=(x[:,2]-x[:,2].mean())/1000; A=np.c_[p[:,0],p[:,1],p[:,0]*z,p[:,1]*z]; b=(p*x[:,:2]).sum(1); q=np.linalg.lstsq(A*w[:,None],b*w,rcond=None)[0]; r=A@q-b; h=np.median(abs(r))*1.5+1e-6; w=1/np.sqrt(1+(r/h)**2)
        z0=x[:,2].mean(); print('\n',sc,'axis x,y at mid height',q[:2].round(0),'drift per 1000 layers',q[2:].round(0),'| median miss of the normals',round(float(np.median(abs(r)))),'voxels; median distance of the sheets from it',round(float(np.median(np.linalg.norm(x[:,:2]-q[:2]-np.outer(z,q[2:]),axis=1)))))
        for k in sorted(K):
            x,gy,gx,n,N=G[k]; z=(x[:,2]-z0)/1000; d=q[:2]+np.outer(z,q[2:])-x[:,:2]; cs=(d*n[:,:2]).sum(1)/np.linalg.norm(d,axis=1); inn=float((cs>0).mean()); F=np.stack([gy,gx,n],-1); o=dict(nodes=N,to_axis=round(inn,3),cos=round(float(np.median(cs)),2),dist=round(float(np.median(np.linalg.norm(d,axis=1)))))
            sol=lambda y: np.linalg.solve(F,(y-x)[...,None])[...,0]
            if sc=='PHerc0139': p=inv(A9,x); L={'2.399':sol(B9(p)),'1.129':sol(B9(B1(inv(A1,p))))}
            elif sc=='PHerc0814': L={'2.399':sol(U8(inv(T8,x)))}
            else: L={'2.215':sol(P2_(inv(P1,x)))}
            for f,D in L.items(): h=10*(1-float(f)/9.362); m=np.median(D,0); lo,hi=np.percentile(D,(5,95),0); o[f]=dict(down=round(h-m[0],2),right=round(h-m[1],2),down_5_95=[round(h-hi[0],1),round(h-lo[0],1)],right_5_95=[round(h-hi[1],1),round(h-lo[1],1)],layers=round(m[2],2))
            R[k[1]]=dict(scroll=sc,**o); print(k[1],'nodes',N,'to axis %.2f cos %+.2f dist %d'%(inn,o['cos'],o['dist']),' | '.join(f"{f}: down {o[f]['down']} {o[f]['down_5_95']} right {o[f]['right']} {o[f]['right_5_95']} layers {o[f]['layers']}" for f in L))
    json.dump(R,open(O+'ALL_PIECES.json','w'),indent=1)
main()
