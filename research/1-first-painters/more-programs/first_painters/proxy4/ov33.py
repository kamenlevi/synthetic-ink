# read-only: surface overlap of the 33 inner windows with A3's four halves, per fold and scroll; split3.py's own share rule
import sys,json,collections
import numpy as np
S='LABS/first_painters/'; sys.path.insert(0,'LABS/TUNERS/code')
from winleak import Leak
J=json.load(open(f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_FINAL.json')); I=J['window_info']; C=json.load(open(f'{S}/data/proxy4/grounds/full255/SPLIT3.json'))['cells']
L={s:Leak(s) for s in ('PHerc0139','PHerc0814','PHerc0500P2')}; K=lambda w:(I[w]['seg'],I[w]['y0'],I[w]['x0'])
def share(X,T):
    r=[0.]
    for s in L:
        x,t=[K(w) for w in X if I[w]['sample']==s],[K(w) for w in T if I[w]['sample']==s]
        assert all(k in L[s].id for k in x+t)
        if not x or not t: continue
        mx,mt=L[s].mask(x),L[s].mask(t); r+=[float(np.nan_to_num(L[s].share(k,mask=mt))) for k in x]+[float(np.nan_to_num(L[s].share(k,mask=mx))) for k in t]
    return max(r)
inn={f:sorted(J['folds'][f]['inner']) for f in '01'}; al=inn['0']+inn['1']
for c in ('0A','0B','1A','1B'):
    tr=C[c]['train']; print(c,'half:',{f'inner fold {f}':round(share(inn[f],tr),4) for f in '01'},'all 33:',round(share(al,tr),4)); bad=[(w,round(share([w],tr),3)) for w in al if share([w],tr)>=.01]; print('   windows >= 1 %:',len(bad),collections.Counter((I[w]['sample'],'fold0' if w in inn['0'] else 'fold1') for w,_ in bad),[v for _,v in bad][:12])
print('components of the 33:',len({I[w]['comp'] for w in al}),'with mid/strong:',len({I[w]['comp'] for w in al if I[w]['letters']['mid']+I[w]['letters']['strong']}),{f:len({I[w]['comp'] for w in inn[f]}) for f in inn})
