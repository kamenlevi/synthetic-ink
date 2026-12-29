"""diag_framecheck.py (lab diverse, DIAGNOSTIC): does REAL ink follow frame s (E.surface of the NEAR bare sites)? Real training halves, own - NEAR1 (pl = NEAR2 - NEAR1), profile by tercile of s, place-bootstrap 95 %.
If the ink sat at a fixed layer z instead, the profile's peak offset would move by minus the tercile's s shift. Beside: painted bare-host E3 vs real s distributions; cmb7sc E1-frame SD (= aligned paint, Sc .45)."""
import json, numpy as np
LB='LABS/'; O=np.arange(-3,9); rng=np.random.default_rng(59)
for h,f,t in (('P4B','p4mirror/big/T_P4_VC_P4B.json','V3F_A_v2c2off'),('P4A','fe3host/out/T_P4_VC_P4A.json','V3CAL_B_v2c2off')):
    J=json.load(open(f'{LB}/{f}')); L=next(v for v in J.values() if isinstance(v,list) and len(v)>500); s=np.array([o['s'] for o in L]); X=np.array([o['depth'] for o in L],float); P=np.array([o['pl_depth'] if o.get('pl_depth') is not None else [np.nan]*12 for o in L],float); pl=np.array([o['place'] for o in L])
    q=np.quantile(s,[0,1/3,2/3,1]); print(h,'real s quantiles',np.percentile(s,[5,25,50,75,95]).round(1))
    V=[v for v in json.load(open(f'{LB}/diverse_v3/out/VIEWS_{t}.json'))['views'] if v['arm']=='D']; print('  painted bare-host E3',np.percentile([v['frames']['E3'] for v in V],[5,25,50,75,95]),' painter s4',np.percentile([v['s4'] for v in V],[5,25,50,75,95]))
    for a in range(3):
        m=(s>=q[a])&(s<=q[a+1]); x=X[m]; u,g=np.unique(pl[m],return_inverse=True); ix=[np.flatnonzero(g==i) for i in range(len(u))]
        bs=np.array([np.nanmean(x[np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))])],0) for _ in range(500)]); lo,hi=np.nanpercentile(bs,[2.5,97.5],0); mu=np.nanmean(x,0); w=np.clip(mu[2:9],0,None)
        print(f'  s in [{q[a]:.1f},{q[a+1]:.1f}] n {m.sum()} med s {np.median(s[m]):.1f}: '+' '.join(f'{o:+d}:{v:+.3f}{"*" if l>0 else ""}' for o,v,l in zip(O,mu,lo))+f'  peak o {O[np.nanargmax(mu)]:+d} centroid(-1..5) {(w*O[2:9]).sum()/w.sum():.2f} | placebo '+' '.join(f'{v:+.3f}' for v in np.nanmean(P[m],0)))
for t in ('V3P_A_cmb7sc','V3P_B_cmb7sc'):
    V=json.load(open(f'{LB}/diverse_v3/out/VIEWS_{t}.json'))['views']; g=lambda V,fr,k: np.array([np.asarray(v[fr][k],float).ravel() if v['frames'].get(fr,-1)>=0 and v.get(fr) else np.full({'depth':12,'edge':9,'dcv':4}[k],np.nan) for v in V])
    for k in ('edge','dcv'): print(t,k,'cmb7sc own-frame SD / U SD(E3) =',(np.nanstd(g([v for v in V if v['arm']=='D'],'E1',k),0)/np.nanstd(g([v for v in V if v['arm']=='U'],'E3',k),0)).round(2),' own-frame mean',np.nanmean(g([v for v in V if v['arm']=='D'],'E1',k),0).round(3))
