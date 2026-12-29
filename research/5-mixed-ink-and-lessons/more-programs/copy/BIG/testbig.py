"""testbig.py: big.py's own tests: the plan, the labels, planted faults (stand-in maker)"""
import os,sys; sys.dont_write_bytecode=True; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/..']; import numpy as np, big as G; bad=0
def say(t,ok): global bad; bad+=not ok; print('PASS' if ok else 'FAIL',t,flush=True)
O=np.load(G.BASE+'/PLAN.npy'); O=np.delete(O,np.load(G.BASE+'/BAD_ROWS.npy'),0); row=lambda A: [tuple(x) for x in A[:,:6].tolist()]
for U in (1000,1120):
    P=G.plan(U); q=P.reshape(-1,16,8); made=P[:,0]==5; m=int(made.sum()); say(f'{U}: {len(P)} rows, {m} made, no window twice',len(P)==16*U and m==round(6.4*U) and np.bincount(P[made,1]).max()==1)
    c=np.cumsum((q[...,0]==5).sum(1)); say('.40 made at every moment, a crop off at most',abs(c-6.4*(np.arange(U)+1)).max()<=1); say("the known rows are BASE's first ones, each once",sorted(row(P[~made]))==sorted(row(O[:16*U-m]))); two=np.sort(q[...,6]*2+q[...,7],1); say('eight turns twice in every update',(two==np.repeat(np.arange(8),2)).all())
import standin as M
r=np.random.default_rng(1); S=G.Strokes(); V=r.integers(80,130,(17,176,176)).astype(np.uint8); p=None
while p is None: p=G.pair(S,r)
o=p[0]; go=lambda V=V: G.one(M.lay,V,o,1,0,0,.7,'0139','teach',(5,5)); v,l,ch,laid,_=go(); w=np.s_[24:152,24:152]
say('ink only under its outline, 0 only under the twin, everything else unknown',(o[1][w][l==1]).all() and (o[0][w][l==0]).all() and (l==1).sum()>300 and (l==0).sum()>300 and np.array_equal(l!=255,laid.any(0))); say('outside of both nothing changed',np.array_equal(v[:,~ch.any(0)],V[:,24:152,24:152][:,~ch.any(0)])); say('the two never touch each other',not ch.all(0)[laid.any(0)].any()); V2=V.copy(); c=np.argwhere(l==1).mean(0).astype(int)+24; q=np.s_[c[0]-8:c[0]+8,c[1]-8:c[1]+8]; V2[(slice(None),)+q]=0; l2=np.full((176,176),255); l2[w]=go(V2)[1]; say('no label on px without data',(l2[q]==255).all())
M.BAD='empty'; l3=go()[1]; say('planted empty (called laid, nothing changed): no px gets a label',(l3==255).all())
for name in ('reach','out'):
    M.BAD=name
    try: go(); say(f'planted {name}: refused',False)
    except AssertionError as e: say(f'planted {name}: refused ({e})',True)
K=G.K.squares(); KS=G.kept_squares(K); say('kept squares: '+str([sum(K[i]['roll']==r for i in KS) for r in G.ROLLS])+', all wholly above the heights',all(K[i]['above'] for i in KS))
print('BIG TEST','PASS' if not bad else f'{bad} FAIL'); sys.exit(bool(bad))
