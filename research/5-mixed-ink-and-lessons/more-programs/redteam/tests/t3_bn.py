"""T3: which running batch-norm numbers did each finished short fine-tune end with? Weights only, no letter, no score. Shift = |mean_arm - mean_start| / sd_start per channel, averaged; and the ratio of sds."""
import torch, glob, numpy as np
F='LABS/first_painters/'; P={511:f'{F}/data/pod_out/mix-0b-a/out/T3__MB__0B__s511.pt',512:f'{F}/data/pod_out/mix-0b-a/out/T3__MB__0B__s512.pt',513:f'{F}/data/pod_out/mix-0b-b/out/T3__MB__0B__s513.pt'}
L=lambda p: torch.load(p,map_location='cpu',weights_only=True)
def sh(a,b):
    m=[];s=[];d=[]
    for k in b:
        if k.endswith('running_mean'):
            v=k.replace('running_mean','running_var'); m.append(((a[k]-b[k]).abs()/b[v].sqrt()).mean().item()); s.append((a[v]/b[v]).sqrt().log().abs().mean().item())
        elif 'body' in k and k.endswith('weight') and a[k].ndim==4: d.append(((a[k]-b[k]).norm()/b[k].norm()).item())
    return np.mean(m),np.mean(s),np.mean(d)
for s in (511,512,513):
    b=L(P[s]); print('start',s)
    for d in ('out','first/out'):
        for f in sorted(glob.glob(f'{F}/loop/ft/{d}/*_p{s}_b{s}.pt')):
            n=f.split('/')[-1].split('_p')[0]
            print(f'  {d:9s} {n:8s} bn mean shift {sh(L(f),b)[0]:.3f} sd, bn sd log-ratio {sh(L(f),b)[1]:.3f}, conv weights moved {sh(L(f),b)[2]:.3f}')
