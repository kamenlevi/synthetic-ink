# dev self-test: make_neigh(strict=False) == frozen Swap.neigh, byte for byte, at P 0.5 on draws k 95000..95039 (not a deciding range)
import os, sys, hashlib
sys.argv=[sys.argv[0]]+sys.argv[1:]
sys.path.insert(0,'LABS/c6/code')
import audit_c6 as AC, c6dial, numpy as np, json, argparse
p=argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack','split','ink','kit','items','hosts')]; p.add_argument('--cfile'); p.add_argument('--r10'); a=p.parse_args(); a.todo,a.steps,a.dry='T1R0:511',19200,False
W=AC.World(a); h=AC.h; W.dial(0.5,W.F,W.F)
def run(fn):
    W.D._neigh=fn; out=[]
    for k in range(95000,95040):
        for i in range(2): e,nb,fr=W.pair(k,i); out.append((h(e['ua']),h(e['ub']),len(nb),tuple(h(n['K']) for n in nb)))
    return out
A=run(type(W.pp).neigh); B=run(c6dial.make_neigh(AC.X15,W.pp,W.px,False)); C=run(W.D.neigh_fn)
print('copy-frozen == frozen:',A==B,'neigh',sum(x[2] for x in A),'| strict differs from frozen:',A!=C,'strict neigh',sum(x[2] for x in C))
