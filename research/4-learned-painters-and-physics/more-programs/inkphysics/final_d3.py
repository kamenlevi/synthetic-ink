"""final_d3.py [dev]: TEST D3 by the test page: does a light share of calculated ink, added to a reader that learned from REAL ink, make it find real ink better? Judge: the NN windows of new139up on the segments of 0139's shut half; labels opened here, once. Every reader's map was made and stored before (maps_NN.py, num_maps.py); this program only adds maps and counts. dev = the same count on D1b's 150 windows, opened before (rehearsal)."""
import sys,os,json,hashlib; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,feats as FE,pub; from scipy import ndimage as ndi
H=pub.H; DEV='dev' in sys.argv; md=lambda f:hashlib.md5(open(f'{H}/{f}','rb').read()).hexdigest(); WT=.25; out=open(f'{H}/out/D3_{"DEV" if DEV else "WORD"}.txt','w')
def say(*a): print(*a,flush=True); print(*a,file=out,flush=True)
if not DEV:
    reg=open(f'{H}/FILED_D3.md5').read(); assert md('the test page') in reg and md('out/MANIFEST_D3.txt') in reg,'rule not filed'; bad=[f for m,f in (q.split() for q in open(f'{H}/out/MANIFEST_D3.txt').read().splitlines()) if md(f)!=m]; assert not bad,bad; assert not os.path.exists(f'{H}/out/D3_COUNTS.npz'),'this test has run'
st,fo,lst=('up','U','UP_LIST') if DEV else ('sNN','UNN','LISTNN'); L=json.load(open(f'{H}/out/{lst}.json')); M=lambda n:np.load(f'{H}/big/N/{st}_{n}.npy'); has=lambda n:os.path.exists(f'{H}/big/N/{st}_{n}.npy')
# an arm = a list of readers (its lots); a reader = a list of lots of real ink whose maps are averaged; a lot = its starts (nets taught twice on the same real ink), averaged first
RL={s:[f'real_{s}']+([f'realb_{s}'] if s<4 else []) for s in (1,2,3,4)}          # lot 4 was taught once
A={'PICTURE net, beside 5,800 real cells':[[RL[s]] for s in (1,2,3,4)],'PICTURE net, beside 23,000 real cells':[[RL[s] for s in (1,2,3,4)]],'NUMBER net, beside 1,440 real cells':[[[f'num_few_{s}_{k}' for k in (0,1)]] for s in range(8)],'NUMBER net, beside 5,414 real cells':[[[f'num_some_{s}_{k}' for k in (0,1)]] for s in range(8)],'NUMBER net, beside all 38,618 real cells':[[[f'num_all_{s}_{k}' for k in (0,1)]] for s in range(2)]}
PT={'PICTURE':dict(calc=[f'calc2_{k}' for k in (1,2,3,4)],other=['calc2f_1']),'NUMBER':dict(calc=[f'num_calc_0_{k}' for k in range(4)],other=[f'num_other_0_{k}' for k in range(4)],shuf=[f'num_shuf_0_{k}' for k in range(4)])}
names=sorted({n for v in A.values() for q in v for t in q for n in t}|{n for p in PT.values() for q in p.values() for n in q}); X={n:M(n) for n in names}; assert all(x.shape==(len(L),64,64) and np.isfinite(x).all() for x in X.values()); say(len(names),'maps, made before the labels were opened')
OK=[]
for j in range(len(L)): z=np.load(f'{H}/big/{fo}/{j}.npz'); OK.append(ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1])
def rk(m,ok): v=m[ok]; a,b,c=np.percentile(v,(16,50,84)); return (m-b)/(c-a+1e-6)          # a window's map on its own scale; no label used
def avg(ns,j): return rk(np.mean([rk(X[n][j],OK[j]) for n in ns],0),OK[j])
def reader(q,j): return avg(q[0],j) if len(q)==1 else rk(np.mean([avg(t,j) for t in q],0),OK[j])
def auc(m,a,b): q=np.sort(m[b]); return ((np.searchsorted(q,m[a],'left')+np.searchsorted(q,m[a],'right'))/2/len(q)).sum()
b0=np.load('DISK/Prizes/atra9/new139up/b0.npy',mmap_mode='r'); use=[];den=[];S={}; put=lambda k,v:S.setdefault(k,[]).append(v)
for j,l in enumerate(L):
    ok=OK[j]
    if ok.sum()<200: continue
    I,J=FE.cells(np.asarray(b0[l[0]])); a,b=ok&(I>.6)&(I+J>.9),ok&(J>.9)&(I<.02)
    if a.sum()<4 or b.sum()<50: continue
    use.append(j); den.append(int(a.sum())); P={(k,q):avg(ns,j) for k,p in PT.items() for q,ns in p.items() if ns}
    for (k,q),m in P.items(): put((k,'alone',q),auc(m,a,b))
    for arm,lots in A.items():
        k=arm.split()[0]; B=[reader(q,j) for q in lots]; f=lambda p,w:np.mean([auc(x+w*p,a,b) for x in B]); put((arm,'base'),np.mean([auc(x,a,b) for x in B])); [put((arm,q,WT),f(P[k,q],WT)) for q in PT[k] if (k,q) in P]; [put((arm,'calc',w),f(P[k,'calc'],w)) for w in (.5,1.)]; one=[f(avg([q],j),WT) for q in PT[k]['calc']]; put((arm,'one calc net',WT),np.mean(one))
        if len(B)>1: put((arm,'real lot more',1.),np.mean([auc(x+B[(i+1)%len(B)],a,b) for i,x in enumerate(B)]))
S={k:np.array(v,float) for k,v in S.items()}; den=np.array(den,float); seg=np.array([L[j][1] for j in use]); win=np.array([L[j][2] for j in use]); np.savez(f'{H}/out/D3_{"DEVCOUNTS" if DEV else "COUNTS"}.npz',use=use,den=den,seg=seg,**{'|'.join(map(str,k)):v for k,v in S.items()}); n=len(use); g=np.unique(win,return_inverse=True)[1]; G=[np.flatnonzero(g==u) for u in range(g.max()+1)]; r=np.random.default_rng(1); I1=[r.integers(0,n,n) for _ in range(4000)]; I2=[np.concatenate([G[u] for u in r.integers(0,len(G),len(G))]) for _ in range(4000)]; al=np.arange(n)
def gain(x,y,sel=None):
    """x less y a real inked cell; 95 % by windows and by windings"""
    f=lambda i:(S[x][i]-S[y][i]).sum()/den[i].sum()
    if sel is not None: return f(sel)
    a,b=np.percentile([f(i) for i in I1],(2.5,97.5)),np.percentile([f(i) for i in I2],(2.5,97.5)); return f(al),a,b,sum((S[x][q]-S[y][q]).sum()>0 for q in G)
say(f'{n} windows with ink, {int(den.sum())} real inked cells, {len(G)} windings; calculated ink weighs {WT}'); ov={o[0]:o for o in json.load(open(f'{H}/out/OVERLAPNN.json'))} if not DEV else {}
for arm in A:
    b=(arm,'base'); k=arm.split()[0]; x,w1,w2,pos=gain((arm,'calc',WT),b); word='HELPS' if min(w1[0],w2[0])>0 else 'HARMS' if max(w1[1],w2[1])<0 else 'NOT SHOWN'; say(f'\n{arm} ({len(A[arm])} lots): real ink alone {S[b].sum()/den.sum():.4f}, with calculated ink {S[arm,"calc",WT].sum()/den.sum():.4f}\n   gain {x:+.4f}  windows [{w1[0]:+.4f}, {w1[1]:+.4f}]  windings [{w2[0]:+.4f}, {w2[1]:+.4f}], up on {pos} of {len(G)}')
    c=[]
    for q in PT[k]:
        if q=='calc': continue
        fair='calc' if len(PT[k][q])==len(PT[k]['calc']) else 'one calc net'          # one net against one net, four against four
        y,v1,v2,_=gain((arm,q,WT),b); d,u1,u2,_=gain((arm,fair,WT),(arm,q,WT)); c.append(u1[0]>0); say(f'   control {"ink on the other face" if q=="other" else "shuffled"}: gain {y:+.4f} [{v1[0]:+.4f}, {v1[1]:+.4f}]; calculated ink ({"four nets" if fair=="calc" else "one net"}) less this control {d:+.4f} [{u1[0]:+.4f}, {u1[1]:+.4f}] {"behaves" if u1[0]>0 else "DOES AS WELL"}')
    say(f'   WORD D3: {word}'+('' if word!='HELPS' or all(c) else ', BUT NOT SHOWN TO BE THE INK (a control does as well)'))
    for w in (.5,1.): y,v1,v2,_=gain((arm,'calc',w),b); say(f'   (no word) weight {w}: {y:+.4f} [{v1[0]:+.4f}, {v1[1]:+.4f}]')
    if (arm,'real lot more',1.) in S: y,v1,v2,_=gain((arm,'real lot more',1.),b); say(f'   (scale) another real lot of the same size: {y:+.4f} [{v1[0]:+.4f}, {v1[1]:+.4f}]; calculated ink brings {x/y:.0%} of it')
    if ov: keep=np.array([i for i,j in enumerate(use) if ov[L[j][0]][5]<.1]); far=np.array([i for i,j in enumerate(use) if ov[L[j][0]][3]<=.1]); say(f'   (no word) without the windows on the canvas of D1: {gain((arm,"calc",WT),b,keep):+.4f} ({len(keep)} windows); without the one that shares papyrus with a lesson window: {gain((arm,"calc",WT),b,far):+.4f}')
say('\nreaders alone:',{f'{a} {q}':round(float(S[a,'alone',q].sum()/den.sum()),4) for a,p in PT.items() for q in p if (a,'alone',q) in S})
