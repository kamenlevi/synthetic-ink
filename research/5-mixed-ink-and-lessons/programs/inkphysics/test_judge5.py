"""test_judge5.py 0139|P4: KNOWN CASES for judge5.py: the true lists (places, cells, windings), 150 invented inner numbers. A good ink | B useless ink | C every winding its own mark (nothing travels) | D rough papyrus carries ink's mark as well | E the net's own answer already points straight at the ink, only noisy | F real ink too faint | G good ink, but a list is cut. What must come out stands beside each."""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J,judge2 as J2
sc=sys.argv[1]; C_=J.C_; t=time.time(); KEEP=('film','smooth','light','thick','rough','roll','blur','seam','twin','mbare')
def meta():
    if sc=='0139': _,_,kind,grp,name,cel,wind=J2.load(''); del _
    else: z=np.load(f'{C_}/IN4.npz'); kind,grp,name,cel=(z[k] for k in ('kind','grp','name','cells')); nb=[int(l.split('bare places')[1].split()[0]) for l in open(f'{J.H}/logs/lists_e9.log') if 'bare places' in l]; ofp=np.repeat(np.arange(len(nb)),nb); wind=np.array([g//1000 if k in ('real','turn') else ofp[g] for k,g in zip(kind,grp)]); kind=np.where(kind=='turn','other',kind); name=np.where(name=='thin','film',name)
    z=np.load(f'{C_}/IN5.npz'); s=z['sc']==sc; wm={int(g):w for g,w,k in zip(grp,wind,kind) if k=='made'}; q=[z[k][s] for k in ('kind','grp','name','cells')]; wind=np.concatenate([wind,[wm[int(g)] for g in q[1]]]); kind,grp,name,cel=(np.concatenate([a,b]) for a,b in zip((kind,grp,name,cel),q)); k=(kind=='real')|np.isin(name,KEEP); return [a[k] for a in (kind,grp,name,cel,wind)]
kind,grp,name,cel,wind=meta(); n=len(kind); p=150; tw={(kind[i],grp[i]):i for i in range(n) if name[i] in ('twin','mbare')}; z7=np.load(f'{C_}/IN7.npz'); say={'A':'PASS and HELPS','B':'FAIL and not HELPS','C':'no PASS, no HELPS','D':'NOT SHOWN TO BE THE INK twice','E':'the net can teach itself as much','F':'NO WORD','G':'NO WORD'}
for case in sys.argv[2:] or 'ABCDEFG':
    r=np.random.default_rng(ord(case)); d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(p)); A=np.linalg.qr(r.standard_normal((p,p)))[0]*np.sqrt(np.geomspace(20,.05,p)); noise=lambda m:(r.standard_normal((m,36,p))@A.T+r.standard_normal((m,1,p))*.5); u=d(); a={'F':.03}.get(case,.42); err={k:d() for k in KEEP}; uw={x:d() for x in np.unique(np.concatenate([wind,z7['wind']]))}; net=.55*u+.84*d() if case!='E' else u
    def mk(nm,w):
        if case=='C': return uw[w] if nm in J.INK or nm=='real' else err[nm]
        if nm=='real': return u
        if nm in J.INK: return {'B':err[nm],'E':.3*u+.95*err[nm]}.get(case,.7*u+.7*err[nm])
        return u if case=='D' and nm=='rough' else .25*u+.97*err[nm] if nm=='blur' else err[nm]
    R=noise(n)
    for i in range(n):
        on=cel[i]==1
        if kind[i]!='real' and name[i] not in ('twin','mbare'): R[i]=R[tw[kind[i],grp[i]]]+.05*r.standard_normal((36,p)); R[i][on]+=a*mk(name[i],wind[i])
        elif kind[i]=='real': R[i][on]+=a*mk('real',wind[i])
    v=net/p; g=lambda X:X@v*6+r.standard_normal(X.shape[:2])*({'E':1.3}.get(case,.15)); D=dict(sc=sc,turn=0.,lot=None,R=R.astype(np.float32),G=g(R),kind=kind,grp=grp,name=name,cel=cel,wind=wind,whole=case!='G')
    if sc=='0139': X=noise(len(z7['win'])); [X[i].__setitem__(z7['cells'][i]==1,X[i][z7['cells'][i]==1]+a*mk('real',z7['wind'][i])) for i in range(len(X))]; D['lot']=dict(R=X.astype(np.float32),G=g(X),cel=z7['cells'],win=z7['win'],wind=z7['wind'])
    o=[]; W=J.count(D,o.append,lots=4,full=False); m=W['CALCULATED INK']; q=W['without kinds set on this scroll']; print(f'CASE {case} must be: {say[case]}\n   WORD 1: {m["w1"]} | WORD 2: {m["w2"]}   share {m["share"][0]:.2f}, gain {m["gain"][0]:+.3f}, less loudest {m["less"][0]:+.3f}   [without its own kinds: {q["w1"]} | {q["w2"]}]  {time.time()-t:.0f}s\n   '+next(l for l in o if 'NET ALONE' in l).split('\n')[0]+' | '+' | '.join(l.split('|')[0].strip()+' '+l.split('|')[1].strip() for l in o if l.startswith(('REAL INK ','LOUDEST','CALCULATED','rough ','roll '))),flush=True)
    if case=='A' and '-v' in sys.argv: print('\n'.join(o))
