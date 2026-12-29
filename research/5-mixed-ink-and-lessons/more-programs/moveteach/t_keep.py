"""the checkpoint copies: right step, right arm, right weights, also when own4.py makes one more reader every 100 steps for its comparison; made-up train() in place of own.py's, no card, no scan"""
import sys, os, tempfile; sys.path.insert(0,'LABS/moveteach/code'); import torch, mt, own4 as O, r0211 as Z
made={}
def fake(seed,K,DEV,out,minutes,d):
    nets={a:Z.Q.reader(seed) for a in O.ARMS}
    for k in range(799,1000):
        if k%100==0 or k==799: Z.Q.reader(seed); O.print(seed,k+1,'3D part, card against processor: 1.0e-06 of its spread',flush=False)
        with torch.no_grad(): [n.weight.fill_(k+1+i/100) for i,n in enumerate(nets.values())]
        if k%50==49 or k in (799,999): O.print(seed,k+1,'2.80 s a step',flush=False)
Z.Q.reader=lambda *a: torch.nn.Linear(1,1); O.train=fake
make=Z.Q.reader; good=[]
for run,n in (('A',24),('B',15)):
  with tempfile.TemporaryDirectory() as t:
    Z.Q.reader=make; O.print=print; mt.CKPT=t; mt.train(run,511,1000,'cpu',t,1,t); f=sorted(os.listdir(t)); ok=len(f)==n and all(abs(float(torch.load(f'{t}/{q}',weights_only=True)['weight'])-(int(q[-7:-3])+mt.RUNS[run].index(q[2:].split('_p')[0])/100))<1e-3 for q in f)
    good.append(ok); print('PASS' if ok else 'FAIL', run, len(f),'copies, each with the weights of its own arm and step')
sys.exit(0 if all(good) else 1)
