"""Reads checks A, B, C, D against DESIGN.md e53e2e63's pre-filed bars, per fold model and pooled. No bar is changed here."""
import json
S='LABS/first_painters/data/cgen4/read1/'; C={k:json.load(open(S+f'CHECK_{k}.json')) for k in ('0','1','p')}
def ins(v,lo,hi): return v[1]>=lo and v[2]<=hi
f=lambda v:f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]"
R=lambda q:[k for k in q if k.endswith('_ratio')]
for k in ('0','1','p'):
    print('\n#### model trained on fold',k if k!='p' else 'BOTH (pooled)')
    for b in ('faint','mid','strong','all'):
        B=C[k]['bins'][b]; A=B['A_strength0_on_blank_vs_untouched']; P=B['A_control_paste_vs_untouched']; T=B['A_alt_taper_vs_untouched']
        bad=[(x.replace('_ratio',''),f(A[x])) for x in R(A) if not ins(A[x],.95,1.05)]; cn=A.get('cnn_auc'); pc=P.get('cnn_auc')
        print(f"{b:6s} n {B['n']} segs {B['n_seg']} | A control CNN {f(pc) if pc else None} {'detected' if pc and pc[1]>.55 else 'NOT DETECTED'} ring.5-1 {f(P['ring_band.5-1_ratio'])} | A CNN {f(cn) if cn else None} {'ok' if cn and cn[1]<=.5 and cn[0]<=.55 else 'FAIL'} | ratios outside [.95,1.05]: {bad or 'none'}")
        print('        taper: CNN', f(T['cnn_auc']) if T.get('cnn_auc') else None, 'outside:', [(x.replace('_ratio',''),f(T[x])) for x in R(T) if not ins(T[x],.95,1.05)] or 'none')
        G=B['B_in_place_ink_vs_real']; print('        B texture outside [.9,1.1]:',[(x.replace('_ratio',''),f(G[x])) for x in R(G) if not ins(G[x],.9,1.1)] or 'none','| tails',{x:f(G[x]) for x in ('q1_diff','q99_diff','q999_diff','empty_bins_diff','zero_diff') if x in G},'| CNN',f(G['cnn_auc']) if G.get('cnn_auc') else None)
        print('        B/C profile:',{x:(v if not isinstance(v,list) or len(v)!=3 else f(v)) for x,v in B['B_C_ink_profile'].items()})
    D=C[k]['D_memorisation']; print('D',{b:(f(D[b]['ratio_gen_over_real'])) for b in ('faint','mid','strong','all')},'control near-copy median',D['control_train_plus_noise_median'])
