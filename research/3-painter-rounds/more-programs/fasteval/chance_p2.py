"""how often would a PERFECT screen (it knows every arm's true mean) fail P2, because the full test's own order was a fluke? True mean = the full test's cell mean + its seed noise (sd .0133 a run on P4A, .009 on P4B); flat prior; places ignored"""
import sys; sys.path.insert(0,'LABS/fasteval/code'); import probe as Q, numpy as np, re, inspect
tr=eval('dict('+re.search(r'tr = dict\((.*?)\)\n',inspect.getsource(Q.selftest)).group(1)+')'); two=('T2Rall','T2R40','T2R10','T2R0','T4R0','U4R0'); r=np.random.default_rng(0); n=20000
def M(h): return {a: tr[a]+r.normal(0,(.0133 if h=='P4A' else .009)/np.sqrt(2 if a in two else 3),n) for a in tr if a=='PUB' or Q.HALF[a]==h}
V={h:M(h) for h in('P4A','P4B')}
for e in (0,.005):
    f={}; bad=np.zeros(n,bool)
    for a,b,v,lo,hi,t in Q.SHOWN:
        h=Q.HALF[a]; g=V[h][a]-V[h][b]+r.normal(0,e,n); w=(g<0) if t==1 else (g<-1.96*max(e,1e-9)); f[a+' > '+b]=w.mean(); bad|=w
    print('screen noise sd',e,'| P2 fails for a sound screen:',round(bad.mean(),3),'| worst orders:',sorted(((round(float(x),3),k) for k,x in f.items()),reverse=True)[:8])
