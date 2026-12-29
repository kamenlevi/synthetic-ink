"""realreal.py : before 'under .60' means anything: do the same simple programs tell PLACE_A's real strokes from PLACE_B's? (the test rules, change 3)"""
import sys; sys.path[:0]=["LABS/sameink/ink211/"]; import tell3 as T,lay3 as L,numpy as np; D=L.Donors(); X=[]; g=[]; pl=[]
for i in D.who:
    m=L.outline(np.asarray(D.R[i])); 
    if m.sum()<700: continue
    X.append(T.feats(np.asarray(D.V[i])[:16,16:144,16:144],m[16:144,16:144])); g.append(D.z['piece'][i]); pl.append(D.z['place'][i][:3])
X,g,pl=np.array(X),np.array(g),np.array(pl); np.savez(L.B+'F_REAL.npz',X=X,g=g,pl=pl); a=pl=='PLACE_A'; print('crops',{k:int((pl==k).sum()) for k in set(pl)},'PLACE_A real against PLACE_B real',T.judges(X[a],X[~a],g[a],g[~a])); [print('  ',*r) for r in T.single(X[a],X[~a],8)]
r=np.random.default_rng(1); u=np.unique(g[a]); h=set(r.permutation(u)[:len(u)//2]); b=np.array([q in h for q in g[a]]); print('inside PLACE_A, one half of the pieces against the other',T.judges(X[a][b],X[a][~b],g[a][b],g[a][~b]))
