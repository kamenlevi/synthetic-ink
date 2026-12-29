""""""
import sys; sys.path.insert(0,'LABS/match/code'); from base import *; from collections import Counter; import zipfile,resource
H='LABS/'; f=H+('ink139/BANK_0139d_32.npz' if sys.argv[1]=='new' else 'match/BANK_0139_32.npz'); Z=np.load(f); s8,don,pl=Z['sd8'],Z['donor'],Z['place'].astype(str); n=len(s8)
def rd(k):
    with zipfile.ZipFile(f).open(k+'.npy') as h:
        np.lib.format.read_magic(h); sh,_,dt=np.lib.format.read_array_header_1_0(h); z=int(np.prod(sh[1:]))*dt.itemsize; out=[]
        for a in range(0,sh[0],50): m=min(50,sh[0]-a); out.append(np.frombuffer(h.read(z*m),dt).reshape((m,)+sh[1:])[:,:,2:-2,2:-2].astype(np.float32).mean((2,3)))
    return np.concatenate(out)
A=rd('ink'); D=A-rd('bare'); Li=[]; S=Side('B'); deep=(s8<=-8+1e-6).all(1); b,P,W,N=32,34,36,20; use=Counter(); L=[]; Ld=[]; nd=nt=0; first=np.argpartition(np.abs(s8+8).mean(1),N)[:N]
for i in np.random.default_rng([900056,66]).permutation(S.n)[:120]:
    sd=S.sd[i]; u0=sd<6; g=np.random.default_rng(int(i)); t=np.pad(np.clip(sd,-8,6),P,mode='edge').astype(np.float32); u=np.pad(u0,P); ys,xs=np.nonzero(u0); oy,ox=g.integers(0,b,2); r=[]
    for y in range(ys.min()-oy,ys.max()+1,b):
        for x in range(xs.min()-ox,xs.max()+1,b):
            q=(slice(y-2+P,y-2+P+W),slice(x-2+P,x-2+P+W)); k=g.integers(0,N)
            if not u[q].any(): continue
            h=cv2.resize(t[q],(8,8),interpolation=cv2.INTER_AREA).ravel(); e=np.abs(s8-h).mean(1); j=np.argpartition(e,N)[:N]; j=j[np.argsort(e[j])][k]; use[int(j)]+=1; r.append(j); nt+=1; nd+=bool((h<=-8+1e-6).all())
    L.append(D[r].mean(0)); Li.append(A[r].mean(0))
L=np.array(L); print(sys.argv[1],'blocks',n,'| wholly deep blocks in the bank',deep.sum(),'from',len(set(don[deep])),'letters',len(set(pl[deep])),'places | their ink minus twin 4-9 %.2f'%D[deep][:,4:10].mean(),'| the 20 the painter can reach for a deep spot: letters',len(set(don[first])),'places',len(set(pl[first])),'4-9 %.2f'%D[first][:,4:10].mean())
c=np.array(sorted(use.values(),reverse=True)); print('  spots filled',nt,'of them deep %.2f'%(nd/nt),'| different blocks used',len(c),'| the 20 most used fill %.2f of all spots'%(c[:20].sum()/nt),'| ink minus twin laid, 4-9: %.2f, sd between hosts %.1f'%(L[:,4:10].mean(),L[:,4:10].mean(1).std()),'| whole bank %.2f'%D[:,4:10].mean(),'| maxrss GB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,2))
Li=np.array(Li); g=np.random.default_rng(5); bt=lambda v: '%.2f [%.2f, %.2f]'%(v.mean(),*np.quantile([v[g.integers(0,len(v),len(v))].mean() for _ in range(2000)],(.025,.975)))
print('  LAID, block means, 120 hosts redrawn (donors are NOT redrawn): ink minus its own surroundings 4-7',bt(Li[:,4:8].mean(1)),'4-9',bt(Li[:,4:10].mean(1)),'8-9',bt(Li[:,8:10].mean(1)),'| twin minus surroundings 4-9',bt((Li-L)[:,4:10].mean(1))); np.savez(H+'ink139/out/PICKS_'+sys.argv[1]+'.npz',ink=Li,diff=L)
