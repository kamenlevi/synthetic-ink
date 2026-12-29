"""diag_ctx.py (lab diverse, DIAGNOSTIC, existing calibration views only): context share split by cause (painted neighbour / own fragment); and the zero-width rows' SD if the paint were read on its own frame (E1), = an ideal E3-placed painter at shift 0."""
import json, numpy as np, os
T={'A':['V3F_A_v2c2off','V3CAL_A_dt2','V3F_A_wa1','V3F_A_dt2wa1','V3F_A_dg3','V3F_A_sv4','V3P_A_cmb7sc','V3FR_A_cmb7sc'],'B':['V3CAL_B_v2c2off','V3CAL_B_dt2','V3CAL_B_dt4','V3C_B_cmb1','V3C_B_cmb7','V3P_B_cmb7sc','V3FR_B_cmb7sc']}
def row(V):
    c=np.array([v['ctx'] for v in V]); n=np.array([v['n_neigh'] for v in V]); f=np.array([v['frag_px'] for v in V]); a=np.array([v['shape'][0] for v in V]); q=np.quantile(a,[0,.25,.5,.75,1])
    return f'n {len(V)} ctx {c.mean():.3f} (SE {np.sqrt(c.mean()*(1-c.mean())/len(V)*2):.3f} if pairs correlated) | neigh>=1 {(n>0).mean():.3f} ctx given neigh {c[n>0].mean():.3f} ctx given none {c[n==0].mean():.3f} | frag>0 {(f>0).mean():.3f} | own dist {np.nanmedian([v["ctx_d"] for v in V]):.1f} | ctx by view a/b {np.mean([v["ctx"] for v in V if v["view"]=="a"]):.3f}/{np.mean([v["ctx"] for v in V if v["view"]=="b"]):.3f} | by area q '+' '.join(f'{c[(a>=q[i])&(a<=q[i+1])].mean():.2f}' for i in range(4))+f' | med boxh {np.median([v["shape"][1] for v in V])} area p5/50/95 {np.percentile(a,[5,50,95]).round(0)}'
for s in 'AB':
    for i,t in enumerate(T[s]):
        J=json.load(open(f'out/VIEWS_{t}.json'))['views']
        if i==0 or 'FR' in t: print(s,t,'U',row([v for v in J if v['arm']=='U']))
        print(s,t,'D',row([v for v in J if v['arm']=='D']))
    J=json.load(open(f'out/VIEWS_{T[s][0]}.json'))['views']; U=[v for v in J if v['arm']=='U']; D=[v for v in J if v['arm']=='D']
    g=lambda V,fr,k,i: np.array([np.asarray(v[fr][k],float).ravel()[i] if v['frames'].get(fr,-1)>=0 and v.get(fr) else np.nan for v in V])
    for nm,k,i in [('o-1','depth',2),('o+0','depth',3),('o+1','depth',4),('o+4','depth',7)]+[(f'edge{j}','edge',j) for j in range(9)]+[('dcvF1','dcv',0),('dcvM1','dcv',1),('dcvF2','dcv',2),('dcvM2','dcv',3)]:
        u=g(U,'E3',k,i); d=g(D,'E1',k,i); print(f'  {s} {nm:6s} U(E3) sd {np.nanstd(u):.4f} | v2 on own frame mean {np.nanmean(d):+.4f} sd {np.nanstd(d):.4f} ratio {np.nanstd(d)/np.nanstd(u):.2f}')
