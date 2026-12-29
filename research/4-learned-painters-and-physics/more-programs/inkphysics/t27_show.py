import pickle,numpy as np
O=pickle.load(open('LABS/inkphysics/out/COV27.pkl','rb')); K=np.arange(-1,6); BD=('2-4','4-8.5','8.5-17'); print(len(O),'windows; share of px with a usable face, ink / bare',np.mean([o['real'][3] for o in O],0).round(2))
rel=lambda c,b:(c-b)/np.sqrt(np.einsum('...i,...j->...ij',np.einsum('...ii->...i',b),np.einsum('...ii->...i',b)))          # change in units of the bare powers
cor=lambda c:c/np.sqrt(np.einsum('...i,...j->...ij',np.einsum('...ii->...i',c),np.einsum('...ii->...i',c)))
names=['real']+[k for k in O[0] if k!='real']; print('mean grey by depth',K.tolist()); mb=np.mean([o['real'][1][1] for o in O],0)
for q in names: x=np.array([(o['real'][1][0] if q=='real' else o[q][1][0])-o['real'][1][1] for o in O]); print(f'  {q:8s}',x.mean(0).round(1).tolist(),'+-',(x.std(0)/len(x)**.5).round(1).tolist() if q=='real' else '')
for bi,bn in enumerate(BD):
    b=np.array([cor(o['real'][0][bi][1]) for o in O]).mean(0); print(f'waves {bn} px: bare likeness of depth k and k+1',np.diag(b,1).round(2).tolist(),' k and k+2',np.diag(b,2).round(2).tolist())
    for q in names:
        c=np.array([o['real'][0][bi][0] if q=='real' else o[q][0][bi][0] for o in O]); B=np.array([o['real'][0][bi][1] for o in O]); lp=np.log(np.einsum('nii->ni',c)/np.einsum('nii->ni',B)); dl=cor(c)-cor(B); s=len(O)**.5
        print(f'   {q:8s} power (log)',lp.mean(0).round(2).tolist(),('+-%.2f'%(lp.std(0).mean()/s)) if q=='real' else '','| likeness k,k+1',np.array([np.diag(x,1) for x in dl]).mean(0).round(3).tolist(),('+-%.3f'%(np.array([np.diag(x,1) for x in dl]).std(0).mean()/s)) if q=='real' else '','| k,k+2',np.array([np.diag(x,2) for x in dl]).mean(0).round(3).tolist())
