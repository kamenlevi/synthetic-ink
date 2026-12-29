"""full6.py FOLDER SIDE dose|rows: ONE full build (about 10 GB, through mem_gate only) on a frozen folder (freeze6.py): the REAL strengths and all of the side's training windows. No reader, no letter's score. Draws k 921000-921199 (tests), 922000-923999 (dose).
dose: the parent's mean labelled ink and blank px and the caps for the rows -> this side's entry in FOLDER/DOSE.json, tested on fresh pairs. rows: every VERSION of the folder (mkver6.py) is painted and checked. Exit code 1 after any FAIL."""
import sys,os,json,time,hashlib,importlib.util as iu; T0=time.time(); F,s,part=os.path.realpath(sys.argv[1]),*sys.argv[2:4]; R5='LABS/loop_r5'; sys.path.insert(0,F); sys.argv=['x']; import dv_measure as DM, dose; import numpy as np
N=DM.dv; os.path.dirname(os.path.abspath(N.__file__))==F or sys.exit('wrong dv.py'); md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); fails=[]; c=(slice(16,144),)*2; BA=json.load(open(f'{F}/BASE.json')); base=BA['base']; T='_test' if BA['test'] else ''; [md(f'{F}/{f}')==m or sys.exit(f'{f} has changed') for f,m in BA['files'].items()]
def say(n,ok,more=''): print(f'{s} {n}:','PASS' if ok else 'FAIL',more,flush=True); ok or fails.append(n)
f0=f'{F}/dials/BASE_{s}.json'; D0=json.load(open(f0))['dials']; D0=dict(D0,Bg=1) if base=='pageblank' else D0; P=DM.Painter(s,f0)
def inst(M,d): M.install(P.pool,P.ink,P.px,P.X15,dict(M.OFF,**{k:v for k,v in d.items() if k in M.OFF}))
def draw(D,k):
    if draw.D is not D: inst(N,D); draw.D=D
    P.X15.LOG=None; return P.pool.duo(np.random.default_rng([P.sm,8686,k,0]))
draw.D=None; df=f'{F}/DOSE.json'
fresh=lambda n,a: range(a,a+n)
def held(d,m,n): r=(m[:,0].mean()/d['ink'],m[:,1].mean()/d['blank']); say(f"(d) {n}: dose held on fresh pairs, means within 8 % of the parent's",max(abs(x-1) for x in r)<.08,f'ink {r[0]:.3f}, blank {r[1]:.3f}')
if part=='dose':
    d=dose.doses(draw,D0,[1500,12500],fresh(800,922000),fresh(200,922000),fresh(500,922000)); print(f'{s} dose {base}: {json.dumps(d)}',flush=True); g=lambda k,**q: dict(D0,Pg=dict(D0['Pg'],**d[k]),**q)
    held(d,dose.count(draw,g('parent'),fresh(500,923000)),'the parent itself, drawn again'); held(d,dose.count(draw,g('whole',Bg=0),fresh(100,923000)),'r6whole'); held(d,dose.count(draw,g('bare',Bg=0),fresh(400,923000)),'r6bare')
    if not fails: J=json.load(open(df)) if os.path.exists(df) else {}; J[s]=dict(d,base_json_md5=md(f'{F}/BASE.json')); json.dump(J,open(df,'w'),indent=1)
    print(f'{s} DONE {"ALL PASS" if not fails else "FAILS "+str(fails)}; {time.time()-T0:.0f} s, peak {DM.rss():.1f} GB'); sys.exit(1 if fails else 0)
q=iu.spec_from_file_location('dv5',f'{R5}/dv.py'); md(f'{R5}/dv.py')==BA['parent']['dv_md5'] or sys.exit("round 5's dv.py is no longer the winner's"); O=iu.module_from_spec(q); q.loader.exec_module(O); names=[n for n in ('r6whole','r6bare','r6mix','r6both') if os.path.exists(f'{F}/VERSION_{n}{T}.json')]; V={n:json.load(open(f'{F}/VERSION_{n}{T}.json')) for n in ['r6parent']+names}
all(v['dv_md5']==md(f'{F}/dv.py') and v['dials_md5'][s]==md(v['dials'][s]) and v['base']==base and v['dose_md5']==md(df) and v['base_json_md5']==md(f'{F}/BASE.json') for v in V.values()) or sys.exit('version md5'); dl=lambda n: json.load(open(V[n]['dials'][s]))['dials']; DO=json.load(open(df))[s]
def run(M,d,ks):
    inst(M,d); draw.D=None; o=[]; t=time.process_time()
    for k in ks: P.X15.LOG=[]; z=P.pool.duo(np.random.default_rng([P.sm,8686,k,0])); e=P.X15.LOG[0]; P.X15.LOG=None; e.pop('En'); e['Ea']=e['Ea'].astype(np.float16); e['Eb']=e['Eb'].astype(np.float16); o.append((z,e))
    run.t=(time.process_time()-t)/len(o); return o
eq=lambda x,y: all(np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(x[:5],y[:5])); ks=range(921000,921012); A=run(O,D0,ks); A_=A if base!='pageblank' else run(N,dl('r6parent'),ks); say("(a) parent row = round 5's own painter, byte for byte (pageblank: apart from the capped extra blanks)",all((eq(x[0],y[0]) if base!='pageblank' else all(np.array_equal(x[0][q],y[0][q]) for q in (0,1,4)) and all(np.array_equal(x[0][q]==1,y[0][q]==1) and not ((y[0][q]==0)&(x[0][q]!=0)).any() for q in (2,3))) for x,y in zip(A,run(N,dl('r6parent'),ks))),f'{len(A)} pairs'); A=A_
VW=lambda E: [(z[2+v],e['K'+'ab'[v]],e['S'+'ab'[v]],e['u'+'ab'[v]],e['E'+'ab'[v]],e) for z,e in E for v in (0,1)]
for n in names:
    E=run(N,dl(n),range(921100,921140)); t=run.t; W=VW(E); say(f"(b) {n}: nothing changes outside a view's own paint reach",all(np.array_equal(u[:,~S],e['B'][:,~S]) for l,K,S,u,D_,e in W)); say(f'(b) {n}: ink labels on own strokes, blank labels on bare, unpainted papyrus',all(not ((l==1)&~K[c]).any() and not ((l==0)&S[c]).any() and not ((l==0)&(e['box'][c]!=0)).any() for l,K,S,u,D_,e in W) if n!='r6mix' else all(not ((l==1)&~K[c]).any() for l,K,S,u,D_,e in W))
    if n!='r6mix': held(DO,dose.count(draw,dl(n),fresh(400 if n=='r6bare' else 100,923400)),n); draw.D=None
    if n=='r6bare': say('(b) r6bare: view 2 is the untouched papyrus; its blanks at ink px of view 1; both kinds of label in view 1',all(np.array_equal(e['ub'],e['B']) and not (z[3]==1).any() and (z[2]==0).any() and e['sb']==-1 for z,e in E) and (DO['bare'].get('xb') or all((z[2][z[3]==0]==1).all() for z,e in E)))
    k=np.array([q[3] for _,e in E for q in e['letters']]); G=[(u.astype(float)-e['B'])[:,K].mean(1) for l,K,S,u,D_,e in W if K.any()]; dt=np.concatenate([np.abs((np.asarray(e['B'],float)+D_)-u)[:,K].ravel()[::50] for l,K,S,u,D_,e in W if K.any()])
    print(f"{s} (c) {n}: painted ink px a painted view {np.mean([K[c].sum() for l,K,S,u,D_,e in W if K.any()]):.0f}; labelled ink {np.mean([(l==1).sum() for l,*_ in W]):.0f}, blank {np.mean([(l==0).sum() for l,*_ in W]):.0f} a crop; strength mean {k.mean():.2f} sd {k.std():.2f}; spots {len(set((e['w'],)+tuple(e['tyx']) for _,e in E))} of {len(E)} pairs, {len(set(e['w'] for _,e in E))} windows; host tries {np.mean([e['tries'] for _,e in E]):.1f}; CPU s a pair {t:.2f}; share of ink values clipped {(dt>.51).mean():.4f}; grey added a layer {np.mean(G,0).round(1).tolist()}",flush=True); del E,W,G
import crops6; HF=dict(A='P4B',B='P4A')[s]
for n in [q for q in ('r6whole','r6bare') if q in names]:
    f=f'{F}/out/CROPS_TEST_{n}_{HF}.npz'; os.path.exists(f) and os.remove(f); crops6.paint(HF,'LOOP',f'{F}/VERSION_{n}{T}.json',921150,921180,f,P); z=np.load(f,allow_pickle=False); X,K,B=z['X'],z['K'],z['bare']; m=len(X); g=np.array([X[i][:,K[i]].mean()-X[i][:,B[i]].mean() for i in range(m) if B[i].sum()>50]); w=np.array([max(np.ptp(np.flatnonzero(k.any(1))),np.ptp(np.flatnonzero(k.any(0)))) for k in K])
    say(f"(t) {n}: crops for T0: right fields, no empty letter, letter and bare never overlap, even places, no crop twice",set(z.files)=={'X','K','bare','other','win','place','k','pair','view','comp','tr'} and X.shape[1:]==(17,128,128) and X.dtype==np.uint8 and K.reshape(m,-1).any(1).all() and not (K&B).any() and all(crops6.CL.even(str(p)) for p in set(z['place'])) and len(set(zip(z['k'].tolist(),z['pair'].tolist(),z['view'].tolist())))==m and (n!='r6bare' or set(z['view'])=={'a'}),f"{m} crops from 60 pairs; paint {g.mean():+.2f} grey, {g.mean()/(g.std(ddof=1)/len(g)**.5):.1f} standard errors; {(w>88).mean():.2f} of them hold letters wider than 88 px")
say('(a) parent row again, after all others',all(eq(x[0],y[0]) for x,y in zip(A,run(N,dl('r6parent'),ks)))); print(f'{s} DONE {"ALL PASS" if not fails else "FAILS "+str(fails)}; {time.time()-T0:.0f} s, peak {DM.rss():.1f} GB')
sys.exit(1 if fails else 0)
