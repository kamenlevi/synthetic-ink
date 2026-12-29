"""lab ink139 read_look.py: the filed read (the test page). Units, rows and bootstrap = lab fine's read_clear.props / Boot (places redrawn 2,000 x)."""
import sys,glob,json; sys.argv=['x']; sys.path.insert(0,'LABS/fine/code'); import read_clear as R, numpy as np, warnings; warnings.simplefilter('ignore'); H='LABS/ink139'
p=[dict(np.load(f)) for f in sorted(glob.glob(H+'/out/L_?.npz'))]; o=np.argsort(np.concatenate([q['idx'] for q in p])); Z={k:np.concatenate([q[k] for q in p])[o] for k in p[0]}; M=np.load(H+'/big/META.npz'); pl,win=M['place'].astype(str),M['win'].astype(str); seg=np.array(['_'.join(w.split('_')[:3]) for w in win]); assert len(Z['idx'])==len(pl)
class B2(R.Boot):
    def __call__(s,v):
        k=np.isfinite(v); w=s.W[:,k]; b=(w@v[k])/np.maximum(w.sum(1),1); return (float(v[k].mean()),*np.quantile(b,(.025,.975,.00625,.99375)))
B=B2(pl); BS=B2(seg); t=lambda q,d=2: f'{q[0]:+.{d}f} [{q[1]:+.{d}f}, {q[2]:+.{d}f}]'; V=('LIE','MOVED','M88','WRONG'); sel=lambda a: {k:v[:,[a,4,5,6]] for k,v in Z.items() if k!='idx'}; P={v:R.props(sel(i)) for i,v in enumerate(V)}; P['PLANT']=R.props(sel(7)); P['BARE']=R.props({k:v[:,[4,5,5,6]] for k,v in Z.items() if k!='idx'})
nr=lambda v: v[:,0]-v[:,1]; fr=lambda v: v[:,0]-v[:,2:4].mean(1)
if __name__=='__main__':
    print(len(pl),'patches',len(set(pl)),'places',len(set(win)),'windows',len(set(seg)),'pieces')
    print('\n1. FINE DETAIL (log ratio), core, letter against near | against far | near, 98.75 %')
    for g in ('0-3','4-7','8-12','13-16'):
        for v in V+('PLANT','BARE'): q=P[v][('a FINE strength',g)]; a,f=B(nr(q)),B(fr(q)); print(f'  layers {g:5s} {v:6s} {t(a,3)} | {t(f,3)} | [{a[3]:+.3f}, {a[4]:+.3f}]')
        q=P['MOVED'][('a FINE strength',g)][:,0]-P['LIE'][('a FINE strength',g)][:,0]; print('        MOVED - LIE',t(B(q),3))
    m=Z['mean'][:,:,0]
    print('\n2. BRIGHTNESS, core, grey, letter - near, by layer'); [print(f'  {v:6s}',' '.join(f'{x:+.1f}' for x in (m[:,i]-m[:,4]).mean(0)),'| far',' '.join(f'{x:+.1f}' for x in (m[:,i]-m[:,5:7].mean(1)).mean(0))) for i,v in enumerate(V)]
    print('  MOVED by layer, near:',' | '.join(f'{l}: {t(B(m[:,1,l]-m[:,4,l]),1)}' for l in range(17))); print('  MOVED - LIE by layer:',' | '.join(f'{l}: {t(B(m[:,1,l]-m[:,0,l]),1)}' for l in range(17)))
    for a,b in ((3,8),(4,8),(8,13),(13,17)):
        for i,v in enumerate(V): d=m[:,i,a:b].mean(1); print(f'  layers {a}-{b-1} {v:6s} near {t(B(d-m[:,4,a:b].mean(1)))} | far {t(B(d-m[:,5:7,a:b].mean((1,2))))}')
        e=lambda i,j: m[:,i,a:b].mean(1)-m[:,j,a:b].mean(1); print('      MOVED - LIE',t(B(e(1,0))),'pieces redrawn',t(BS(e(1,0))),'| MOVED - WRONG',t(B(e(1,3))),'| M88 - MOVED',t(B(e(2,1))),'| near - far (must hold 0)',t(B(m[:,4,a:b].mean(1)-m[:,5:7,a:b].mean((1,2)))),'| planted',t(B(e(7,4))))
    w=[]; g=np.random.default_rng(1); u=np.unique(pl); ix=[np.flatnonzero(pl==k) for k in u]
    for i in (0,1): d=(m[:,i]-m[:,4]); print('  peak layer',V[i],int(d.mean(0).argmax()),'95 %',np.percentile([d[np.concatenate([ix[k] for k in g.integers(0,len(u),len(u))])].mean(0).argmax() for _ in range(2000)],(2.5,97.5)))
    print('\n3. HOW FAR IT STANDS OUT: grey / spread of (near - far1)/sqrt2 between spots; share of patches brighter than near')
    for a,b in ((4,8),(8,13),(3,11)):
        s=np.std(m[:,4,a:b].mean(1)-m[:,5,a:b].mean(1))/np.sqrt(2)
        for i,v in enumerate(V[:2]): d=m[:,i,a:b].mean(1)-m[:,4,a:b].mean(1); print(f'  layers {a}-{b-1} {v:6s} {d.mean()/s:+.2f} spreads (spread {s:.1f} grey) | brighter in {(d>0).mean():.2f} of patches (places redrawn {t(B((d>0).astype(float)))})')
    from numpy import nanmean
    E=[-99,-30,-22,-18,-15,-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,15,20,30]; pf=Z['prof']
    print('\n4. BY PX FROM THE OUTLINE (minus = inside), letter - near, grey; n patches')
    for a,b in ((4,8),(8,13),(3,11)):
        print(f'  layers {a}-{b-1}')
        for j in range(len(E)-1):
            d=[pf[:,i,j,a:b].mean(1)-pf[:,4,j,a:b].mean(1) for i in range(4)]; n=np.isfinite(d[0]).sum()
            if n>=30: print(f'    {E[j]:4d}..{E[j+1]:3d} n {n:3d}',' | '.join(f'{v} {t(B(x),1)}' for v,x in zip(V,d)))
    json.dump({v:{f'{k[0]}|{k[1]}':[*B(nr(q)),*B(fr(q))[:3]] for k,q in P[v].items()} for v in P},open(H+'/out/LOOK_ROWS.json','w'),indent=0,default=float)
    print('\nALL ROWS where MOVED is beyond 3 standard errors or differs from LIE beyond 3:'); se=lambda q: (q[2]-q[1])/3.92+1e-9
    for k in P['MOVED']:
        a=B(nr(P['MOVED'][k])); l=B(nr(P['LIE'][k])); d=B(P['MOVED'][k][:,0]-P['LIE'][k][:,0]); f=B(fr(P['MOVED'][k]))
        if abs(a[0]/se(a))>=3 or abs(d[0]/se(d))>=3: print(f'  {k[0]:52s} {k[1]:5s} LIE {t(l,3)} | MOVED {t(a,3)} | far {t(f,3)} | MOVED - LIE {t(d,3)}')
