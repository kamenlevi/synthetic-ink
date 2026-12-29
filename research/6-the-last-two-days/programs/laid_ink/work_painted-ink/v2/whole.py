"""whole.py make TAG ROLL N SEED LIB | score TAG : the shipped tool from end to end. Library as `bank` builds it from the public store, places = the tests' bare hosts, strokes: moved by lot, and new outlines as `windows --strokes shapes` draws them."""
import sys;sys.path.insert(0,'LABS/PUBLISH_DEC/painted-ink');import numpy as np,time,cv2,os
from painted_ink import realink as R,library as L,strokes as ST
D='LABS/PUBLISH_DEC/work_painted-ink/v2/tmp/net/';H=np.load('LABS/PUBLISH_DEC/work_painted-ink/v2/rerun/same/hosts.npz');cut=lambda a:a[:16,16:144,16:144];ARMS=('real','moved','mtwin','shapes','stwin','none')
def make(tag,roll,n,seed,lib):
    t=time.time();lib=[d for d in L.load(lib) if d.scroll.endswith(roll)];g=np.random.default_rng([seed,int(roll[:4])]);V=H['V'][H['roll']==roll];W={k:[] for k in ARMS};K={k:[] for k in ('real','moved','shapes')};F=[]
    good=[d for d in lib if R.main_stroke(d.marks).sum()>=900]
    for j in range(n):
        d=good[j%len(good)];v=V[int(g.integers(len(V)))];a=R.move(v,d);free=np.ones((160,160),bool);o=ST.lay_strokes(free,g,.2);b,u=R.paint(v,o,lib,g)
        if b is None:F.append(j);continue
        for k,x in dict(real=d.stack,moved=a.inked,mtwin=a.twin,shapes=b.inked,stwin=b.twin,none=v).items():W[k].append(cut(x))
        K['real'].append(R.main_stroke(d.marks)[32:128,32:128]);K['moved'].append(R.main_stroke(d.marks)[32:128,32:128]);K['shapes'].append((b.key==1)[32:128,32:128])
    np.savez(f'{D}{tag}-{roll}.npz',**{k:np.stack(v) for k,v in K.items()});np.save(f'{D}{tag}-{roll}_win.npy',np.concatenate([np.stack(W[k]) for k in ARMS]));print(tag,roll,len(lib),'donors',len(W['real']),'places, not covered',len(F),round(time.time()-t),'s',flush=True)
def score(tag):
    from scipy.stats import rankdata
    def auc(a,b):a,b=a[::5],b[::5];q=rankdata(np.r_[a,b]);return (q[:len(a)].sum()-len(a)*(len(a)+1)/2)/len(a)/len(b)
    A={k:[] for k in ('real','moved','shapes','bareM','bareS','twinM','twinS')};E=lambda m:cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8))>0;rl=[]
    for q in ('0139','0841','0009B'):
        if not os.path.exists(f'{D}{tag}-{q}_out.npy'):continue
        z=np.load(f'{D}{tag}-{q}.npz');n=len(z['real']);y=dict(zip(ARMS,np.load(f'{D}{tag}-{q}_out.npy').reshape(6,n,96,96)));rl+=[q]*n
        for j in range(n):
            m,s=E(z['moved'][j]),E(z['shapes'][j])
            for k,v in dict(real=y['real'][j][m],moved=y['moved'][j][m],shapes=y['shapes'][j][s],bareM=y['none'][j][m],bareS=y['none'][j][s],twinM=y['mtwin'][j][m],twinS=y['stwin'][j][s]).items():A[k].append(v)
    rl=np.array(rl);c=lambda k,i:np.concatenate([A[k][j] for j in i])
    for s in ('all','0139','0841','0009B'):
        i=np.arange(len(rl)) if s=='all' else np.flatnonzero(rl==s)
        if len(i):print(s,len(i),'real',round(auc(c('real',i),c('bareM',i)),3),'moved',round(auc(c('moved',i),c('bareM',i)),3),'shapes',round(auc(c('shapes',i),c('bareS',i)),3),'| twin moved',round(auc(c('twinM',i),c('bareM',i)),3),'twin shapes',round(auc(c('twinS',i),c('bareS',i)),3),'| middle answer real, moved, shapes, bare',*(round(float(np.median(c(k,i))),3) for k in ('real','moved','shapes','bareM')))
if __name__=='__main__':make(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]) if sys.argv[1]=='make' else score(sys.argv[2])
