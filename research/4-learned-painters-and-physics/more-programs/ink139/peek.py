import sys,json; sys.path[:0]=['LABS/fine/code']; import scroll as S, numpy as np
s=json.load(open(f'{S.PK}/STORES.json'))['stores']
for w in ('fx_0139_PLACE_2048_3072','fx_0139_PLACE_2048_2048'):
    q=s[w]; v=S.rows(f'{S.PK}/sv_{q[0]}.npy')(q[1]); t,P=S.tp(q); m=(v>0).all(0); r=[slice(0,96),slice(96,928),slice(928,1024)]
    print(w); print('scan px there',[[round(float(m[a,b].mean()),2) for b in r] for a in r]); print('pap',[[round(float(P[a,b].mean()),2) for b in r] for a in r]); print('label',[[round(float((t[a,b]>=128).mean()),3) for b in r] for a in r])
    z=np.flatnonzero(~P.any(0)); y=np.flatnonzero(~P.any(1)); print('empty cols',len(z),z[:1],z[-1:],'rows',len(y),y[:1],y[-1:])
