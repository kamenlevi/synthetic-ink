"""dev9d.py: DEVELOPMENT, epoch 9's stored numbers: calculated ink (film + smooth, stage 384) TOGETHER with the net's own loudest tenth (finer stages, or all), beside the net's answer: does the ink add anything to what the net can teach itself? The same with the seam, the noughts and real ink in the ink's place. Weights: g + K (ink part + loud part)."""
import sys,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,dev9 as D; t0=time.time(); A,P=D.S_('0139'),D.S_('P4'); full=(A.X,A.T,A.l['X'],A.A,P.X,P.T,P.A)
def cut(c): f=lambda A_:{k:(a[:,c],b[:,c],w) for k,(a,b,w) in A_.items()}; A.X,A.T,A.l['X'],A.A=full[0][:,c],full[1][:,c],full[2][:,c],f(full[3]); P.X,P.T,P.A=full[4][:,c],full[5][:,c],f(full[6])
S={}; ST={'384':np.arange(640,1024),'fine':np.arange(1024,1360),'all':np.arange(1360)}
for st,T in (('384',('film+smooth','real','seam','roll','rough','loudA')),('fine',('loudA','real','film+smooth')),('all',('loudA','real','film+smooth'))):
    c=ST[st]; cut(c); L=30.*len(c)/1360; J={t:('L',[(t,1)]) for t in T}; O,OL,gz,gl=A.run(J,L,True); Q,_,gp,_=P.run({k:v for k,v in J.items() if k!='seam'},L,True)
    for t in T: S[t,st]=(O[t],OL[t],Q.get(t))
print(f'scores {time.time()-t0:.0f}s',flush=True); C=(A.c,A.cl,P.c); G=(gz,gl,gp); own=[c(g) for c,g in zip(C,G)]; fm=lambda r:f'{r[0]:+.4f} [{r[1][0]:+.3f}, {r[1][1]:+.3f}] [{r[2][0]:+.3f}, {r[2][1]:+.3f}]'
def sc(parts,K,j): return G[j]+K*sum(w*S[p][j] for p,w in parts)
print('beside the net, gain [by windows] [by windings]: picks 0139 | lots 0139 | picks Paris 4')
base={}
for lab,parts,K in [('loudest, all stages',[(('loudA','all'),1)],.5),('loudest, fine stages',[(('loudA','fine'),1)],.5),('loudest, fine, K 1',[(('loudA','fine'),1)],1.),('ink 384',[(('film+smooth','384'),1)],.5),('ink 384, K 1',[(('film+smooth','384'),1)],1.),
  ('ink 384 + loudest fine, .25 each',[(('film+smooth','384'),.5),(('loudA','fine'),.5)],.5),('ink 384 + loudest fine, .5 each',[(('film+smooth','384'),1),(('loudA','fine'),1)],.5),('ink 384 + loudest fine, 1 each',[(('film+smooth','384'),1),(('loudA','fine'),1)],1.),('ink 384 + loudest all, .5 each',[(('film+smooth','384'),1),(('loudA','all'),1)],.5),
  ('SEAM 384 + loudest fine, .5 each',[(('seam','384'),1),(('loudA','fine'),1)],.5),('ROLL 384 + loudest fine, .5 each',[(('roll','384'),1),(('loudA','fine'),1)],.5),('loudest 384 + loudest fine, .5 each',[(('loudA','384'),1),(('loudA','fine'),1)],.5),('REAL 384 + loudest fine, .5 each',[(('real','384'),1),(('loudA','fine'),1)],.5),('REAL all, K 1',[(('real','all'),1)],1.),('REAL all',[(('real','all'),1)],.5)]:
    o=[]
    for j in range(3):
        if any(S[p][j] is None for p,_ in parts): o.append('-'); continue
        q=C[j](sc(parts,K,j)); base[lab,j]=q; o.append(fm(C[j].diff(q,own[j])))
    print(f'{lab:38s} | '+' | '.join(o))
print('\nwhat the ink adds to the net teaching itself (ink 384 + loudest fine, .5 each, less ...):')
for lab in ('loudest, fine stages','loudest, fine, K 1','loudest, all stages','loudest 384 + loudest fine, .5 each','SEAM 384 + loudest fine, .5 each','ROLL 384 + loudest fine, .5 each','REAL 384 + loudest fine, .5 each','REAL all','REAL all, K 1'): print(f'  {lab:38s} | '+' | '.join(fm(C[j].diff(base['ink 384 + loudest fine, .5 each',j],base[lab,j])) if (lab,j) in base else '-' for j in range(3)))
print(f'{time.time()-t0:.0f}s')
