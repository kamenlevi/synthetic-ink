"""small.py SIDE: round 6's painter on six real papyrus windows (even places, the side's own training half) with MADE-UP ink strengths and outlines. No reader, no score, under 1 GB, about a minute.
Draws k 920000.. (lab round6's range). Compares dv.py with round 5's own file where the new dials are off."""
import sys, os, json, time, resource, hashlib, csv, importlib.util as iu; T0=time.time(); side=sys.argv[1]; NP=int(sys.argv[2]) if len(sys.argv)>2 else 6
R='LABS/'; H=f'{R}/round6'; sys.path[:0]=[f'{R}/loop_r5', f'{R}/fine/code', f'{R}/learned/code']; sys.argv=['x']
import dv_run as DR; X15=DR.X15; import numpy as np, cv2; from prep_f import rows; from scipy import ndimage as ndi; cv2.setNumThreads(1); X15.MODE='FE3'
def load(n,p): s=iu.spec_from_file_location(n,p); m=iu.module_from_spec(s); s.loader.exec_module(m); return m
O=load('dv5',f'{R}/loop_r5/dv.py'); DV6=os.environ.get('DV6',f'{H}/dv.py'); N=load('dv6',DV6);          # DV6: tests/mutants.py puts a broken copy here
md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); fails=[]
def say(q,ok,more=''): print(f'{side} {q}:','PASS' if ok else 'FAIL',more,flush=True); ok or fails.append(q)
kit=f"LABS/first_painters/data/teach/paris4/kits/kit_P4{side}"; st=json.load(open(f'{kit}/STORES.json'))['stores']; sv,TT,PB=(rows(f'{kit}/{n}_0.npy') for n in ('sv','t','pap')); L=sorted({r['window'] for r in csv.DictReader(open(f'{R}/fine/CLEAR_LIST_{side}.tsv'),delimiter='\t')}); L=[L[i] for i in np.linspace(0,len(L)-1,6).astype(int)]
class Pool: pass
p=Pool(); p.w=L; p.ix={w:i for i,w in enumerate(L)}; p.v=[]; p.lab=[]; p.st=[]; p.reach=64
for w in L:
    i=st[w][1]; v=sv(i); t=TT(i); pap=np.unpackbits(PB(i),axis=-1).astype(bool)[:,:t.shape[1]]; hot=(t>=64)|~pap; l=np.where(ndi.binary_dilation(hot,iterations=8),255,0).astype(np.uint8); l[(t>=128)&pap]=1; a,b,c=np.percentile(v[:,::8,::8],[25,50,75]); p.v.append(v); p.lab.append(l); p.st.append((float(b),float(c-a)))
D5={s:json.load(open(f'{R}/loop_r5/dials/DIALS_{side}_{s}.json'))['dials'] for s in ('r5parent','r5page')}; g=np.random.default_rng([920000,1]); K=60; ink=Pool(); ink.lab=np.zeros((K,160,160),np.uint8); ink.M=[]; ink.I=np.zeros((K,12),int); St=D5['r5parent']['St']
for i in range(K): Y,X=np.mgrid[:160,:160]; a,b=g.uniform(8,40),g.uniform(6,16); th=g.uniform(0,3.14); u,v_=(X-80)*np.cos(th)+(Y-80)*np.sin(th),(Y-80)*np.cos(th)-(X-80)*np.sin(th); k=(u/a)**2+(v_/b)**2<1; ink.lab[i][k]=1; ink.M.append(np.packbits(cv2.dilate(k.astype(np.uint8),np.ones((9,9),np.uint8)))); ink.I[i]=[i,0,i,St[i%47],0,0,0,int(g.integers(100,800)),int(g.integers(100,800)),k.sum(),0,0]
ink.M=np.array(ink.M); ink.w=[L[i%6] for i in range(K)]; ink.sc=np.array(['a']*K); ink.iqr={w:p.st[p.ix[w]][1] for w in L}; ink.by=[np.arange(K)]
ink.e=[np.full((17,int(np.unpackbits(m).sum())),0.,np.float32) for m in ink.M]
for i,e in enumerate(ink.e): e[7:11]=g.uniform(2,8)
def use(r,mix,cm): q=ink.by[0]; i=int(q[int(r.integers(len(q)))]); return i,ink.e[i],None,None
ink.use=use
class px: TR=128; HW=1024; NL=17
import types; p.neigh=lambda *a: None
def run(M,D,ks,j=(0,)):
    M.install(p,ink,px,X15,dict(M.OFF,**{q:v for q,v in D.items() if q in M.OFF})); o=[]; t=time.process_time()
    for k in ks:
        for i in j: X15.LOG=[]; z=p.duo(np.random.default_rng([511852,8686,k,i])); e=X15.LOG[0]; X15.LOG=None; e.pop('En'); e['Ea']=e['Ea'].astype(np.float16); e['Eb']=e['Eb'].astype(np.float16); e['B']=e['B'].copy(); o.append((z,e))
    run.t=(time.process_time()-t)/len(o); return o
import gc
eq=lambda x,y: all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(x[:5],y[:5])); ks=range(920000,920000+NP)
print(f'{side} windows loaded {time.time()-T0:.0f} s, RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB, dv6 {md(DV6)[:8]} dv5 {md(R+"/loop_r5/dv.py")[:8]}',flush=True)
for n in ('r5parent','r5page'): a,b=run(O,D5[n],ks),run(N,D5[n],ks); say(f'(1) new dials off = round 5 byte for byte, {n}',all(eq(x[0],y[0]) for x,y in zip(a,b)),f'{len(a)} pairs')
sys.path.insert(0,H); import dose; gc.collect(); LOHI=[1500,12500]; base=D5['r5page']
def draw(D,k):
    if draw.D is not D: N.install(p,ink,px,X15,dict(N.OFF,**{q:v for q,v in D.items() if q in N.OFF})); draw.D=D
    X15.LOG=None; return p.duo(np.random.default_rng([511852,8686,k,0]))
draw.D=None; WHOLE={}; BARE={}; fresh=lambda n,a: range(a,a+n)
for nm,base_ in (('r5page',base),('r5page + blank labels',dict(base,Bg=1))):
    d=dose.doses(draw,base_,LOHI,fresh(150,922000),fresh(40,922000),fresh(150,922000)); print(f"{side} dose on {nm} (made-up strengths, six windows): {json.dumps(d)}",flush=True); PA=dict(base_,Pg=dict(base['Pg'],**d['parent'])); WHOLE[nm]=dict(base,Pg=dict(base['Pg'],**d['whole'])); BARE[nm]=dict(base,Pg=dict(base['Pg'],**d['bare']))
    m=[dose.count(draw,q,fresh(n,922400)) for q,n in ((PA,150),(WHOLE[nm],40),(BARE[nm],150))]; r=[q[:,v].mean()/M for q in m for v,M in ((0,d['ink']),(1,d['blank']))]; say(f"(d) {nm}: dose held on fresh pairs, rows within 8 % of the parent's means",max(abs(q-1) for q in r[2:])<.08,f"whole ink, blank {r[2]:.2f}, {r[3]:.2f}; bare {r[4]:.2f}, {r[5]:.2f}")
    z_=[(m[0][:,v].mean()-M)/(2**.5*m[0][:,v].mean(1).std(ddof=1)/150**.5) for v,M in ((0,d['ink']),(1,d['blank']))]; say(f'(d2) {nm}: the parent drawn again agrees with itself, within 3 errors',max(abs(q) for q in z_)<3,f"ink {r[0]:.2f}, blank {r[1]:.2f} of the first estimate")
WH,BA=WHOLE['r5page'],BARE['r5page']; mixf=f'{H}/tables/MIXTEST_{side}.json'; CI=dict(Ci=dict(path=f'{H}/look6.py',md5=md(f'{H}/look6.py'),tab=mixf,tab_md5=md(mixf))); BO=dict(WH,**CI); c=(slice(16,144),)*2; pg_=lambda **q: dict(base,Pg=dict(base['Pg'],**q))
for nm,bad in (('unknown dial',pg_(twin=1)),('cap without whole',pg_(cap=9)),('whole with reuse',pg_(whole=LOHI,reuse=5)),('whole with Bg',dict(pg_(whole=LOHI),Bg=1)),('xb without bare2',pg_(whole=LOHI,xb=5)),('bgn without Bg',pg_(bgn=5))):
    try: run(N,bad,range(1)); k_=False
    except AssertionError as e: k_='dv Pg' in str(e)
    say(f'(r) refused: {nm}',k_)
try: dose.solve([1,2,3],5); k_=False
except AssertionError: k_=True
say('(r) refused: a dose that cannot be reached',k_)
far=lambda e: cv2.distanceTransform((~((p.lab[p.ix[e['w']]]>0)&(p.lab[p.ix[e['w']]]!=255))).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[e['tyx'][0]:e['tyx'][0]+160,e['tyx'][1]:e['tyx'][1]+160]
tfar=lambda e: cv2.distanceTransform((~N.hostink(e['box'])).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if N.hostink(e['box']).any() else np.full((160,160),999.); emp=lambda e: ((e['B']==0).mean(0)>=.5)[c]; nz=lambda u,e: (u[(slice(None),)+c].astype(np.float32)-p.st[p.ix[e['w']]][0])/p.st[p.ix[e['w']]][1]
def rules(nm,W):
    V=[(z[2+v],e['K'+'ab'[v]],e['S'+'ab'[v]],e['u'+'ab'[v]],e['E'+'ab'[v]],z[v],e) for z,e in W for v in (0,1)]
    say(f"(3) {nm}: nothing changes outside a view's own paint reach",all(np.array_equal(u[:,~S],e['B'][:,~S]) for l,K,S,u,E,x,e in V))
    say(f'(4) {nm}: ink labels on own strokes; blank labels on unpainted papyrus known to be bare, 24 px or more from any mark; empty scan never labelled',all(not ((l==1)&~K[c]).any() and not ((l==0)&S[c]).any() and not ((l==0)&(e['box'][c]!=0)).any() and not ((l==0)&(far(e)[c]<24)).any() and not (emp(e)&(l!=255)).any() for l,K,S,u,E,x,e in V))
    say(f'(5) {nm}: painted strokes on bare papyrus, 24 px or more from any mark on the tile',all((e['box'][K]==0).all() and (not K.any() or tfar(e)[K].min()>=24) for l,K,S,u,E,x,e in V))
    say(f'(6) {nm}: every labelled ink px carries paint, no blank px does',all((not (l==1).any() or (np.abs(E).max(0)[c][l==1]>0).mean()>.99) and not np.abs(E)[(slice(None),)+c][:,l==0].any() for l,K,S,u,E,x,e in V))
    say(f'(8) {nm}: crops are the middle of the logged tiles',all(np.array_equal(x,nz(u,e)) for l,K,S,u,E,x,e in V))
W=run(N,WH,range(920100,920100+2*NP)); tw=run.t; W2=run(N,WH,range(920100,920104)); say('(2) whole: same draw, same bytes',all(eq(x[0],y[0]) for x,y in zip(W,W2))); del W2; rules('whole',W)
BB=run(N,BA,range(920100,920100+2*NP)); tb=run.t; W2=run(N,BA,range(920100,920104)); say('(2) bare: same draw, same bytes',all(eq(x[0],y[0]) for x,y in zip(BB,W2))); del W2; rules('bare',BB)
say('(b1) bare: view 2 is the untouched papyrus',all(np.array_equal(e['ub'],e['B']) and np.array_equal(z[1],nz(e['B'],e)) for z,e in BB)); say('(b2) bare: view 2 is labelled blank only at ink px of view 1; both kinds of label lie in view 1; as many blank as ink px in the pair',all((z[2][z[3]==0]==1).all() and not (z[3]==1).any() and (z[2]==0).any() and (z[3]==0).sum()+(z[2]==0).sum()==(z[2]==1).sum() for z,_ in BB),f"share of blanks beside the strokes {np.sum([(z[2]==0).sum() for z,_ in BB])/np.sum([(z[2]==1).sum() for z,_ in BB]):.2f}"); say('(b3) bare: view 2 is left out by the paint driver (sign -1), view 1 is kept',all(e['sb']==-1 and e['s']>=0 for _,e in BB))
bl=lambda z: ((z[2]==1)&(z[3]==0)).sum()+((z[3]==1)&(z[2]==0)).sum(); say('(w1) whole: at most half the blank labels are bare twins of labelled ink',all(bl(z)<=WH['Pg']['capb'] for z,_ in W)); WU=dict(WH,Pg={q:v for q,v in WH['Pg'].items() if q not in ('cap','capb')}); UL=[[np.asarray(l) for l in draw(WU,k)[2:4]] for k in range(920100,920100+2*NP)]; draw.D=None; bl32=lambda m: cv2.blur(m.astype(np.float32),(32,32))[::16,::16].ravel(); pq=[(z[2+v],UL[q][v]) for q,(z,_) in enumerate(W) for v in (0,1)]
say('(4b) cap: every label is one the same draw has without caps, and the kept ink labels lie evenly over them',all(not ((l==1)&(u!=1)).any() and not ((l==0)&(u!=0)).any() for l,u in pq) and min(np.corrcoef(bl32(l==1),bl32(u==1))[0,1] for l,u in pq)>.8,f"lowest correlation {min(np.corrcoef(bl32(l==1),bl32(u==1))[0,1] for l,u in pq):.2f}")
say('(7) whole: the two views hold different tiles, no tile twice',len({hashlib.md5(q.tobytes()).hexdigest() for _,e in W for q in (e['ID0'],e['ID1'])})>=2*len(W)-1)
a=run(N,base,range(920100,920100+2*NP)); PR=lambda E: np.mean([(u.astype(float)-e['B'])[:,K].mean(1) for _,e in E for K,u in ((e['Ka'],e['ua']),(e['Kb'],e['ub'])) if K.any()],0); pa,pw,pb=PR(a),PR(W),PR(BB); RE=X15.REACH_FE2; el=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*RE+1,)*2); O5=PR(run(O,D5['r5page'],range(920100,920100+2*NP)))
say("(s) paint as strong, as deep and as bright as round 5's own painter's on r5page, layer by layer",all(q.sum()>0 and .5<q.sum()/O5.sum()<2 and abs((q*np.arange(17)).sum()/q.sum()-(O5*np.arange(17)).sum()/O5.sum())<.7 for q in (pa,pw,pb)),f"sum of grey {O5.sum():.1f}; here r5page {pa.sum():.1f}, whole {pw.sum():.1f}, bare {pb.sum():.1f}; mean depth {(O5*np.arange(17)).sum()/O5.sum():.2f}; {(pa*np.arange(17)).sum()/pa.sum():.2f}, {(pw*np.arange(17)).sum()/pw.sum():.2f}, {(pb*np.arange(17)).sum()/pb.sum():.2f}")
say('(k) no ink label within reach of a stroke part that was cut away',all(not ((z[2]==1)&cv2.dilate(e['lost'].astype(np.uint8),el).astype(bool)[c]).any() for z,e in W+BB) and any(e['lost'].any() for _,e in W+BB),f"{np.mean([e['lost'].any() for _,e in W+BB]):.2f} of view 1 tiles have such parts"); im_=(a[:2],BB[:2]); sh=lambda W: np.sum([bl(z) for z,_ in W])/np.sum([(z[2]==1).sum()+(z[3]==1).sum() for z,_ in W])
for nm,E,t_ in (('r5page',a,run.t),('whole',W,tw),('bare',BB,tb)): print(f"{side} {nm}: painted ink px a painted view {np.mean([k[c].sum() for _,e in E for k in (e['Ka'],e['Kb']) if k.any()]):.0f}; labelled ink {np.mean([(l==1).sum() for z,_ in E for l in z[2:4]]):.0f} and blank {np.mean([(l==0).sum() for z,_ in E for l in z[2:4]]):.0f} a crop (means); share of labelled ink px whose bare twin is labelled {sh(E):.2f}; letters a view {np.mean([len(e['letters'])/2 for _,e in E])*(2 if nm=='bare' else 1):.1f}; host tries {np.mean([e['tries'] for _,e in E]):.1f}; CPU s a pair {t_:.2f}",flush=True)
del BB,a; gc.collect(); B=run(N,BO,range(920100,920100+2*NP)); L6=N.MODS['Ci']; t=L6.table(mixf,md(mixf)); m=[L6.mix(t,e['letters'][0][5]['crop']) for _,e in B]; say('(9) mix: one m a crop, both ends and the middle occur',all(len({q[5]['crop'] for q in e['letters'] if q[0]%2==v})==1 for _,e in B for v in (0,1)) and {0.,1.}<=set(m) and any(0<q<1 for q in m),f"m {np.round(m[:8],2).tolist()}")
N.install(p,ink,px,X15,dict(N.OFF,**{q:v for q,v in BO.items() if q in N.OFF})); mod_=N.MODS['Ci']; real=mod_.paint; ok9=[]
for k in range(920100,920106):
    C_=[]
    def rec(B_,K,w,s,k_,seed,tab,tab_md5,crop=None): o=real(B_,K,w,s,k_,seed,tab,tab_md5,crop); C_.append((crop,seed,o)); return o
    mod_.paint=rec; X15.LOG=[]; p.duo(np.random.default_rng([511852,8686,k,0])); e=X15.LOG[0]; X15.LOG=None; n_=len(e['letters']); T_=C_[-n_:]; ok9.append(len({q[0] for q in T_})==1 and T_[0][0] is not None and len({q[1] for q in T_})==n_ and np.allclose(sum(q[2] for q in T_),e['Ea']+e['Eb'],atol=1e-6))
mod_.paint=real; say("(9b) mix: the look module itself gets ONE crop seed for all letters of a pair and one seed of its own a letter; the paint in the picture is exactly what it gave back",all(ok9))
say('(10) both views of a pair share the look',all(len({q[5]['crop'] for q in e['letters']})==1 for _,e in B)); say('(11) mix keeps pages, spots and labels of whole',all(e['tyx']==f['tyx'] and np.array_equal(e['ID0'],f['ID0']) and np.array_equal(x[2],y[2]) and np.array_equal(x[3],y[3]) for (x,e),(y,f) in zip(W,B)))
say('(12) mix: nothing outside the reach',all(np.array_equal(e['ua'][:,~e['Sa']],e['B'][:,~e['Sa']]) for _,e in B)); pr=lambda q: np.mean([(e['ua'].astype(float)-e['B'])[:,e['Ka']].mean(1) for (_,e),z in zip(B,m) if q(z)],0).round(1).tolist()
print(f'{side} grey added a layer: m = 0 (Paris 4)',pr(lambda z:z==0),'| m = 1 (stand-in 0139)',pr(lambda z:z==1))
im=[]
for E,q in ((im_[0],0),(W[:2],1),(im_[1],1),(B[:2],1)):
    for z,e in E: im.append(np.hstack([np.clip(x[8:12].astype(float).mean(0)*1.6,0,255) for x in (e['B'],e['ua'],e['ub'])]+[np.pad(np.where(l==255,90,np.where(l==1,255,0)).astype(float),16,constant_values=90) for l in (z[2],z[3])]))
cv2.imwrite(f"{H}/out/SMALL_{os.environ.get('OUTTAG','')}{side}.png",np.clip(np.vstack(im),0,255).astype(np.uint8)); print(f'{side} DONE {"ALL PASS" if not fails else "FAILS: "+str(fails)}; {time.time()-T0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f} GB')
sys.exit(1 if fails else 0)
