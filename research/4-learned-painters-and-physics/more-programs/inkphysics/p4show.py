import sys,glob,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,bench as BE,pub; from scipy import ndimage as ndi
H=pub.H; B={int(f.split('_')[-1][:-4]):np.load(f) for f in glob.glob(f'{H}/big/P4/base_*.npz')}; ok={j:ndi.binary_erosion(z['n']>.9) for j,z in B.items()}; sd=np.sqrt(np.mean([BE.level(z['X'],ok[j])[ok[j]].var(0) for j,z in B.items()],0)); real=np.array([-.07,-.03,.06,.20,.12,.01,-.01,.15,.56,.65,.48,.25,-.01,.14,.50,.55,.39,.20,-.02,.10,.35,.38,.28,.14,0,.05,.13,.22,.20,.12,-.01,-.06,-.07,-.02,.05,.05,-.05,-.10,-.10,-.05,-.04,-.06]); s=lambda m:' | '.join(' '.join(f'{x:+.2f}' for x in m[6*i:6*i+6]) for i in range(7)); print('layers 0-2 3-5 6-8 9-11 12-13 14-16 of: grey | w3 | w6 | w12 | w24 | like6 | like12'); print(f'{"REAL (LAYOUT)":14s}',s(real))
for q in sys.argv[1:]:
    o=[];n=[];d=[]
    for j,z in B.items():
        try: u=np.load(f'{H}/big/P4/{q}_{j}.npz')
        except FileNotFoundError: continue
        c=ok[j]&(z['m'].reshape(64,16,64,16).mean((1,3))>.9)
        if c.sum()<5: continue
        o.append((BE.smooth(BE.level(u['Y'],ok[j],sd),ok[j])-BE.smooth(BE.level(z['X'],ok[j],sd),ok[j]))[c].sum(0)); n.append(c.sum()); d.append(u['d'])
    m=np.sum(o,0)/np.sum(n); print(f'{q:14s}',s(m),f'  likeness {m@real/np.sqrt((m@m)*(real@real)):+.2f} size {np.sqrt((m@m)/(real@real)):.2f} cells {sum(n)}'); print('                grey change by layer',np.mean(d,0).round(1).tolist())
