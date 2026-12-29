"""net_share.py: the stored maps of net_open.py counted again: share of what the real lesson brings, with errors by whole windows and by whole windings"""
import sys; src=open('LABS/inkphysics/code/net_open.py').read().split("for name in sys.argv[1:]:")[0]; exec(src); names=['calc_1','calc_2','real_1','real_2','calc2_1','calc2_2']+sys.argv[1:]
R={n:np.array([[BE.auc_w(m,*Z[i]).sum(),Z[i][0].sum()] for m,i in zip(np.load(f'{H}/big/N/open_{n}.npy'),idx)]) for n in names}; wd=np.array([BE.wind(W[i][0]) for i in idx]); print('windings',len(set(wd)),'inked px',int(sum(q[1] for q in R['real_1'])))
host={BE.wind(W[i][0]) for i in range(len(W)) if (W[i][5],W[i][6]) in hostw}; lesson={BE.wind(W[i][0]) for i in used}; print('windings of these windows that also hold a host patch',len(set(wd)&host),', a real lesson window',len(set(wd)&lesson))
rng=np.random.default_rng(1); G=[np.flatnonzero(wd==u) for u in sorted(set(wd))]; n=len(idx)
def val(names_,ix): return np.mean([R[k][ix,0].sum()/R[k][ix,1].sum() for k in names_])
def share(a,b,ix): return (val(a,ix)-.5)/(val(b,ix)-.5)
re=['real_1','real_2']; al=np.arange(n)
for nm,a in (('first generator',['calc_1','calc_2']),('second generator',['calc2_1','calc2_2']))+tuple((x,[x]) for x in sys.argv[1:]):
    s=[share(a,re,rng.integers(0,n,n)) for _ in range(4000)]; g=[share(a,re,np.concatenate([G[j] for j in rng.integers(0,len(G),len(G))])) for _ in range(4000)]; dd=[val(a,ix)-val(re,ix) for ix in (rng.integers(0,n,n) for _ in range(4000))]
    print(f'{nm:18s} {val(a,al):.3f} against {val(re,al):.3f}: share {share(a,re,al):.2f}, windows [{np.percentile(s,2.5):.2f}, {np.percentile(s,97.5):.2f}], windings [{np.percentile(g,2.5):.2f}, {np.percentile(g,97.5):.2f}]; difference {val(a,al)-val(re,al):+.3f} [{np.percentile(dd,2.5):+.3f}, {np.percentile(dd,97.5):+.3f}]')
