"""diag_pred.py (lab diverse, DIAGNOSTIC, no new draws; v2 02:2x: the view key 'k' is the BATCH index (o.update overwrote it), so strength k is recovered from the own-frame depth at o=+1, scaled to mean .663 = the mean k implied by cmb7sc / dg3's E1 dose ratio 1.28 at Sc .45): linear prediction of the graded rows if v2's paint sat exactly on the E3 surface with layer shift j and strength k -> 1 + Sc (k - 1). Per letter: x' = x_own(E1 frame) * k'/k.
Depth at shift j: own offset o - j. dose / edge / dcv: own-frame values (their layers s+1, s+2 carry amounts (.1243, .1040) at j 0, (.1040, .1243) at j +1: same sum)."""
import json, numpy as np
BN=['<=-6','-6..-4','-4..-2','-2..0','0..2','2..4','4..6','6..8','8..11']
LS=(.1243+.1040,.1040+.1243+.1040)   # edge = mean over s+1..s+3: amounts at j 0 / j +1
T={'A':('V3F_A_v2c2off','P4B'),'B':('V3CAL_B_v2c2off','P4A')}
for s,(t,h) in T.items():
    J=json.load(open(f'out/VIEWS_{t}.json'))['views']; U=[v for v in J if v['arm']=='U']; D=[v for v in J if v['arm']=='D']; TB={r['row']:r for r in json.load(open(f'out/TABLE_{h}_{t}_D.json'))['rows']}
    y=np.array([v['E1']['depth'][4] for v in D],float); k=.663*y/np.nanmean(y); print(s,'k mean/sd/p5/p50/p95',k.mean().round(3),k.std().round(3),np.percentile(k,[5,50,95]).round(3))
    g=lambda V,fr,kk,i: np.array([np.asarray(v[fr][kk],float).ravel()[i] if v['frames'].get(fr,-1)>=0 and v.get(fr) else np.nan for v in V])
    for Sc in (1.,.8,.6,.5,.45,.3):
        r=(1+Sc*(k-1))/np.maximum(k,.02); out=[]
        for nm,kk,i,tn in [(f'o{o:+d}','depth',o+3,f'depth o={o:+d} (E4)') for o in (-1,0,1,2,3)]+[('dose','dose',0,'core dose (s+1, s+2 over CORE)')]+[(f'edge{j}','edge',j,'EDGE '+BN[j]) for j in range(9)]+[('dcvF1','dcv',0,'dCV FINE s+1'),('dcvM1','dcv',1,'dCV MIDDLE s+1'),('dcvF2','dcv',2,'dCV FINE s+2'),('dcvM2','dcv',3,'dCV MIDDLE s+2')]:
            u=np.nanstd(g(U,'E3',kk,i)); a=[]
            for j in (0,1):
                x=g(D,'E1',kk,i-j if kk=='depth' else i)*r*(LS[j]/LS[0] if kk=='edge' else 1.); b=TB.get(tn,{}).get('band') if tn else None; m=np.nanmean(x); a.append(f'j{j} {m:+.3f}'+('' if not b else '*' if b[1]<=m<=b[2] else '!')+f' sd/U {np.nanstd(x)/u:.2f}')
            out.append(nm+' '+' '.join(a))
        print(f' {s} Sc {Sc}: '+' | '.join(out))
