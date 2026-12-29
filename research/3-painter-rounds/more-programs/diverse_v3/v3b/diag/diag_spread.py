"""diag_spread.py (lab diverse, 21 Dec, DIAGNOSTIC, no grade): where does the per-letter SD of the zero-width rows come from? Uses EXISTING calibration views (k 100000..100299) only.
Per frame E1..E4: mean / SD of depth o, dose, edge for U (v2 control file) and D (c2off, dg3, cmb7sc). Splits the letter-to-letter variance into frame offset (E3 - s4) classes: between-class = misplacement, within = strength."""
import json, numpy as np, sys
F={'A':[('c2off','V3F_A_v2c2off'),('dg3','V3F_A_dg3'),('cmb7sc','V3P_A_cmb7sc')],'B':[('c2off','V3CAL_B_v2c2off'),('cmb7sc','V3P_B_cmb7sc')]}
for side in 'AB':
    for nm,t in F[side]:
        V=[v for v in json.load(open(f'out/VIEWS_{t}.json'))['views'] if v['arm']=='D']
        for arm,VV in ((('U',[v for v in json.load(open(f'out/VIEWS_{t}.json'))['views'] if v['arm']=='U']),) if nm=='c2off' else ())+((nm,V),):
            s4=np.array([v['s4'] for v in VV]); print(f'== {side} {arm} n {len(VV)} s4<0 {(s4<0).sum()}')
            for fr in ('E1','E2','E3','E4'):
                ok=np.array([v['frames'].get(fr,-1)>=0 and v.get(fr) is not None for v in VV]); d=np.array([v['frames'].get(fr,-1) for v in VV])-s4
                X=np.array([v[fr]['depth'] if o else [np.nan]*12 for v,o in zip(VV,ok)],float); dose=np.array([v[fr]['dose'] if o else np.nan for v,o in zip(VV,ok)],float); ed=np.array([v[fr]['edge'] if o else [np.nan]*9 for v,o in zip(VV,ok)],float)
                print(f'  {fr} ok {ok.sum()} offset d=frame-s4: '+' '.join(f'{q}:{(d[ok]==q).mean():.2f}' for q in range(-4,5))+f' |d|>4 {(abs(d[ok])>4).mean():.2f}')
                print('     depth mean',np.round(np.nanmean(X,0),3)); print('     depth sd  ',np.round(np.nanstd(X,0),3)); print(f'     dose {np.nanmean(dose):.4f} sd {np.nanstd(dose):.4f}  edge mean',np.round(np.nanmean(ed,0),4))
                if fr=='E3':
                    for lab,y in (('depth idx3',X[:,3]),('dose',dose),('edge6..8',ed[:,7])):
                        m=ok&np.isfinite(y); c=np.clip(d[m],-6,6); yy=y[m]; bt=sum((c==q).sum()*(yy[c==q].mean()-yy.mean())**2 for q in np.unique(c))/len(yy); print(f'     {lab}: var share between frame-offset classes {bt/yy.var():.2f}')
