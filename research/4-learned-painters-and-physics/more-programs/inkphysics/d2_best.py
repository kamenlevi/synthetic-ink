"""d2_best.py SCROLL: AN UPPER BOUND, not a result (weights use labels): how well could ANY mix of my ingredients do? Ingredients: all made marks of out/D2F_<scroll>.json, the tilt of each of free.py's ten numbers and of the old four, 0139's real look. A linear rule in the space they span, weights taught by real ink of the other pieces; and forward choice: which ingredients carry it."""
import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,d2_free as D2,bench as BE; H=D2.H; nm=sys.argv[1]; D=D2.load(nm); t9=np.array(json.load(open(f'{H}/out/FREE_TARGET.json'))['0139']); Z=np.concatenate([d['Z'][d['ok']][::2] for d in D]); g=np.concatenate([d['g'][d['ok']][::2] for d in D]); C=np.cov(Z.T); C=C+.05*np.trace(C)/42*np.eye(42); G=np.linalg.inv(C); O=json.load(open(f'{H}/out/D2F_{nm}.json')); V={k:np.array(v[2:]) for k,v in O.items()}
for i,n in enumerate(D2.NM): V['tilt '+n]=((g[:,i]-g[:,i].mean())[:,None]*(Z-Z.mean(0))).mean(0)
V["0139's look"]=np.load(f'{H}/out/LOOK_a.npz')['real']; seg=np.array([d['seg'] for d in D]); F=np.unique(seg); F=[F[k::5] for k in range(5)] if len(F)>5 else [[s] for s in F]; J=[i for i,d in enumerate(D) if d['a'].sum()>=4 and d['b'].sum()>=50]; den=sum(D[i]['a'].sum() for i in J); M=np.array([D[i]['Z'][D[i]['a']].mean(0)-D[i]['Z'][D[i]['b']].mean(0) for i in J]); wt=np.array([D[i]['a'].sum()**.5 for i in J])
def score(names):
    S=0; P=np.array([V[n]/np.sqrt(V[n]@G@V[n]) for n in names]) if names else None
    for fo in F:
        te=np.isin(seg,fo); tr=[q for q,i in enumerate(J) if not te[i]]; m=np.average(M[tr],axis=0,weights=wt[tr])
        if P is None: w=G@m
        else: W=(G@P.T); A=W.T@C@W; w=W@np.linalg.solve(A+.02*np.trace(A)/len(A)*np.eye(len(A)),W.T@m)
        for i in J:
            if te[i]: S+=BE.auc_w(D[i]['Z']@w,D[i]['a'],D[i]['b']).sum()
    return S/den
real=score([]); f=lambda x:(x-.5)/(real-.5); one=sorted(((f(score([n])),n) for n in V),reverse=True); print(f'PHerc {nm}: real, other pieces {real:.4f}. Single ingredients (sign free):',', '.join(f'{n} {x:.2f}' for x,n in one[:9])); print('  all made marks together',round(f(score(list(O))),2),'| all tilts',round(f(score([n for n in V if n.startswith("tilt")])),2),'| everything',round(f(score(list(V))),2)); C_=[one[0][1]]
for _ in range(4): b=max((f(score(C_+[n])),n) for n in V if n not in C_); C_.append(b[1]); print(f'  + {b[1]}: {b[0]:.2f}')
